"""Linear-algebra builtins in programs: both machines, check refusals, aborts.

A program using factorizations, solves, record results and spectral
functions has the same log joint on the reference machine and the compiled
runtime as a closed form computed with Torch and SciPy. Values agree to
``1e-10``: the matrices have condition numbers below 1e1, and every quantity
is a sum of at most a few dozen double-precision terms.
"""

import ast
from collections.abc import Callable
from pathlib import Path
import math
import subprocess
from types import ModuleType

import numpy as np
import pymc
import pyro
import pytensor
from pytensor.tensor import TensorVariable
import pytest
import scipy.linalg
import scipy.stats
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads, parse
from quivers.program import HostValue, Program
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.kernel_application import eager_kernel
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.tensor_kernels import KernelNative, KernelRefused, SingularSystem
from quivers.transpile import (
    UnsupportedConstruct,
    available_targets,
    runtime_pymc,
    transpile,
)
from quivers.transpile._builtin_spellings import KEYWORD_CALL_TARGETS
from quivers.transpile.plan import _record_fields
from quivers.qiec.terms import Local, TensorKernel, Var
from quivers.qiec.canonical import tensor_type
from quivers.qiec.kinds import NAT
from quivers.qiec.types import (
    REAL,
    IndexLiteral,
    RecordType,
    RowField,
    TypeExpr,
    TypeRow,
    product_type,
)
from tests.transpile._tools import require_tool

_PROGRAM = """
object Resp : FinSet 3

object Values : Real 1

program model(a : Real[Fin 3, Fin 3], b : Real[Fin 3]) : Resp -> Values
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

object Values : Real 1

program model(mu : Real[Fin 3]) : Resp -> Values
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

family Measurement : Type = Real

program model(a : Real[Fin 2, Fin 2], c : Real[Fin 3]) : Resp -> Measurement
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

object Values : Real 1

program model(a : Real[Fin 2, Fin 2], b : Real[Fin 2]) : Resp -> Values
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


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("extent", [2, 128])
def test_triangular_solve_checks_column_major_results_on_replay(invalid, extent):
    source = f"""
object Resp : FinSet {extent}

family Measurement : Type = Real

program model(a : Real[Fin {extent}, Fin {extent}], b : Real[Fin {extent}, Fin {extent}]) : Resp -> Measurement
    let solved = triangular_solve(a, transpose(b), lower=true)
    let m = sum(solved * solved)
    observe y : Resp <- Normal(loc=m, scale=1.0)
    return y

export model
"""
    program = _compiled(loads(source))
    run = torch.zeros(1, dtype=torch.long)
    lower = torch.eye(extent, dtype=torch.float64)
    rhs = torch.arange(1, extent * extent + 1, dtype=torch.float64).reshape(
        extent, extent
    )
    observed = torch.zeros(extent, dtype=torch.float64)
    values = {"a": lower, "b": rhs, "y": observed}
    solved = torch.linalg.solve_triangular(lower, rhs.T, upper=False)
    assert solved.T.is_contiguous() and not solved.is_contiguous()
    expected = (
        torch.distributions.Normal((solved * solved).sum(-1), 1.0)
        .log_prob(observed)
        .sum()
        .reshape(1)
    )

    with torch.no_grad():
        torch.testing.assert_close(program.log_joint(run, values), expected)
        torch.testing.assert_close(program.log_joint(run, values), expected)
        rhs[-1, -1] = invalid
        with pytest.raises(SingularSystem, match="triangular_solve"):
            program.log_joint(run, values)
        rhs[-1, -1] = extent * extent
        torch.testing.assert_close(program.log_joint(run, values), expected)


_TRANSPILED = """
object Resp : FinSet 3

family Measurement : Type = Real

program model(left : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Resp -> Measurement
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
    "kron": (
        "reindex_axis[Fin 9](reindex_axis[Fin 9](kron(covariance, covariance)), axis=0)",
        "r[0, 0] * v",
    ),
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
        or not (
            spelling.keywords
            or spelling.constants
            or len(spelling.fields) != len(spec.outputs)
        )
    ):
        rendered = _rendered(transpile(module, target=target))
        if target in KEYWORD_CALL_TARGETS or not spec.outputs:
            assert ".".join(spelling.path) in rendered
        else:
            # A field of a record is computed by its own function, and the
            # mean reads one field.
            assert any(".".join(path) + "(" in rendered for path in spelling.fields)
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

object Values : Real 1

program model(left : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Resp -> Values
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


_EXECUTED_PYMC = """
object Resp : FinSet 3

object Values : Real 1

program model(left : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Resp -> Values
    let scale <- sample HalfNormal(scale=1.0)
    let covariance = scale * scale * left
    let e = eigh(covariance)
    let d = slogdet(covariance)
    let f = qr(covariance, mode="complete")
    let spectral = e.values + d.logabs * v + matmul(f.q, matmul(f.r, v))
    let lower = cholesky(covariance)
    let solved = solve(covariance, v) + triangular_solve(lower, v, lower=true)
    let flipped = transpose(left)
    let product = kron(left, flipped)
    let shaped = matmul(covariance, diagonal(covariance)) + trace(product) * v
    let powered = matmul(matrix_power(covariance, n=2), v) + det(covariance) * v
    let values = svdvals(left) + eigvalsh(covariance) + matmul(diag(v), v)
    let m = spectral + solved + shaped + powered + values + matmul(expm(0.1 * inverse(covariance)), v)
    observe y : Resp <- Normal(loc=m, scale=0.5)
    return y

export model
"""


def test_the_rendered_pymc_model_scores_as_the_reference_machine():
    # Every kernel PyMC spells, records and keyword options included, built
    # into a PyMC model whose joint density is read at the same point.
    namespace: dict[str, Callable[..., pymc.Model] | ModuleType] = {
        "pymc": pymc,
        "np": np,
    }
    exec(_rendered(transpile(parse(_EXECUTED_PYMC), target="pymc")), namespace)
    build = namespace["build_model"]
    assert callable(build)
    model = build(y=_Y.numpy(), left=_A.numpy(), v=_B.numpy())
    joint = model.compile_logp(jacobian=False)
    reference = loads(_EXECUTED_PYMC).run(
        "model",
        _host(_A),
        _host(_B),
        data={"y": _host(_Y)},
        sites={"scale": _S},
        seed=0,
    )
    assert reference.log_joint is not None
    assert float(joint({"scale_log__": np.log(_S)})) == pytest.approx(
        float(reference.log_joint), rel=_PYMC_RTOL, abs=0.0
    )


@pytest.mark.parametrize(
    ("call", "total"),
    [
        # Each result is reduced to a number, so the program is well typed
        # and the call reaches the renderer.
        ("matrix_power(stack_batch, n=2)", "sum(sum(sum(r)))"),
        ("kron(stack_batch, left)", "sum(sum(sum(r)))"),
    ],
)
def test_pymc_refuses_a_batched_call_of_a_function_without_batch_axes(call, total):
    source = """
object Resp : FinSet 3

object Values : Real 1

program model(left : Real[Fin 3, Fin 3], batch : Real[Fin 2, Fin 3, Fin 3]) : Resp -> Values
    let scale <- sample HalfNormal(scale=1.0)
    let stack_batch = scale * batch
    let r = CALL
    let mu = TOTAL * scale
    observe y : Resp <- Normal(loc=mu, scale=0.5)
    return y

export model
""".replace("CALL", call).replace("TOTAL", total)
    with pytest.raises(UnsupportedConstruct) as refusal:
        transpile(parse(source), target="pymc")
    assert any(
        "no leading batch axes, and the call passes one of rank 3" in kind
        for kind in refusal.value.kinds
    ), refusal.value.kinds


def test_pymc_sums_the_diagonal_of_every_matrix_of_a_batch():
    # The first and second axes of the batch differ in length, so a trace along
    # any other pair of axes gives other values.
    batch = np.arange(18.0).reshape(2, 3, 3) ** 1.5 / 40
    source = """
object Resp : FinSet 3

object Values : Real 1

program model(batch : Real[Fin 2, Fin 3, Fin 3]) : Resp -> Values
    let scale <- sample HalfNormal(scale=1.0)
    let r = trace(scale * batch)
    let mu = sum(r * r)
    observe y : Resp <- Normal(loc=mu, scale=0.5)
    return y

export model
"""
    namespace: dict[str, Callable[..., pymc.Model] | ModuleType] = {
        "pymc": pymc,
        "np": np,
    }
    exec(_rendered(transpile(parse(source), target="pymc")), namespace)
    build = namespace["build_model"]
    assert callable(build)
    model = build(y=_Y.numpy(), batch=batch)
    joint = float(model.compile_logp(jacobian=False)({"scale_log__": np.log(_S)}))
    traces = [sum(_S * batch[k, i, i] for i in range(3)) for k in range(2)]
    torch.testing.assert_close(
        torch.einsum("kii->k", torch.from_numpy(_S * batch)),
        torch.tensor(traces, dtype=torch.float64),
    )
    mean = sum(value**2 for value in traces)
    expected = scipy.stats.halfnorm.logpdf(_S) + sum(
        scipy.stats.norm.logpdf(float(y), mean, 0.5) for y in _Y
    )
    assert joint == pytest.approx(expected, rel=1e-13, abs=0.0)


#: A program binding every kernel Stan and Turing spell to a name of its own,
#: on the program's data, and combining the names into the response mean.
_POSITIONAL_TARGETS = """
object Resp : FinSet 3

object Values : Real 1

program model(left : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Resp -> Values
    let scale <- sample HalfNormal(scale=1.0)
    let chol = cholesky(left)
    let solved = solve(left, v)
    let both = solve(left, left)
    let t = trace(left)
    let ld = logdet_pd(left)
    let ev = eigvalsh(left)
    let flipped = transpose(left)
    let sv = svdvals(flipped)
    let o = outer(v, v)
    let dg = diag(v)
    let ex = expm(left)
    let inv = inverse(left)
    let dgl = diagonal(inv)
    let ls = lstsq(left, v, 1e-10)
    let rk = matrix_rank(left, 1e-10)
    let lg = logm_spd(left)
    let sq = sqrtm_spd(left)
    let pw = powm_spd(left, 0.5)
    let dt = det(left)
    let mean = matmul(chol, v) + solved + matmul(both, v) + t * v + ld * v + ev + sv + matmul(o, v) + matmul(dg, v) + matmul(ex, v) + dgl + ls + rk * v + matmul(lg, v) + matmul(sq, v) + matmul(pw, v) + dt * v
    let mu = scale * mean
    observe y : Resp <- Normal(loc=mu, scale=0.5)
    return y

export model
"""


def test_stan_typechecks_a_program_calling_every_kernel_it_spells(tmp_path):
    rendered = _rendered(transpile(parse(_POSITIONAL_TARGETS), target="stan"))
    for name in ("cholesky", "solve", "lstsq", "matrix_rank", "powm_spd", "expm"):
        assert f"qvr_{name}(" in rendered
    path = tmp_path / "model.stan"
    path.write_text(rendered)
    result = subprocess.run(
        [require_tool("stanc"), "--info", str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_turing_renders_a_program_calling_every_kernel_it_spells_as_julia():
    rendered = _rendered(transpile(parse(_POSITIONAL_TARGETS), target="turing"))
    # A kernel binding is the helper's whole result, not a broadcast of it.
    assert "  chol = qvr_cholesky(left)" in rendered
    assert "@. qvr_" not in rendered
    result = subprocess.run(
        [
            require_tool("julia"),
            "--startup-file=no",
            "--quiet",
            "-e",
            "let src=read(stdin,String), pos=1; while pos<=ncodeunits(src); "
            "expr,pos=Meta.parse(src,pos;raise=true); expr===nothing && break; end; end",
        ],
        input=rendered.encode(),
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


_RUNTIME_TURING = (
    Path(__file__).resolve().parents[2] / "src/quivers/transpile/runtime_turing.jl"
)


def _julia_literal(value: torch.Tensor) -> str:
    rows = value.tolist()
    if value.dim() == 1:
        return "[" + ", ".join(repr(float(x)) for x in rows) + "]"
    return "[" + "; ".join(" ".join(repr(float(x)) for x in row) for row in rows) + "]"


def _field(
    name: str,
    position: int,
    *operands: torch.Tensor,
    **options: bool | int | float | str,
) -> torch.Tensor:
    """One field, in label order, of a record kernel's eager result."""
    result = eager_kernel(name)(*operands, **options)
    assert isinstance(result, tuple)
    field = result[position]
    assert isinstance(field, torch.Tensor)
    return field


def test_the_julia_helpers_compute_each_kernel_as_the_runtime_does():
    # The helpers Turing grafts, run under Julia's LinearAlgebra on a general
    # matrix, a symmetric positive-definite one whose upper triangle holds
    # noise (each helper of a self-adjoint operand reads the lower), a
    # rank-deficient one, a tall one, and a table held as rows.
    torch.manual_seed(1)
    general = torch.randn(4, 4, dtype=torch.float64)
    root = torch.randn(4, 4, dtype=torch.float64)
    spd = root @ root.T + 4 * torch.eye(4, dtype=torch.float64)
    noisy = torch.tril(spd) + torch.triu(general, 1)
    deficient = torch.randn(5, 3, dtype=torch.float64)
    deficient[:, 2] = deficient[:, 0] + 1e-13 * deficient[:, 1]
    v = torch.randn(4, dtype=torch.float64)
    b = torch.randn(4, 2, dtype=torch.float64)
    w = torch.randn(5, dtype=torch.float64)
    tall = torch.randn(5, 3, dtype=torch.float64)
    factor = torch.linalg.cholesky(spd)
    cases = {
        "qvr_transpose(g)": eager_kernel("transpose")(general),
        "qvr_adjoint(g)": eager_kernel("adjoint")(general),
        "qvr_diag(v)": eager_kernel("diag")(v),
        "qvr_diagonal(g)": eager_kernel("diagonal")(general),
        "qvr_trace(g)": eager_kernel("trace")(general),
        "qvr_outer(v, v)": eager_kernel("outer")(v, v),
        "qvr_kron(g, s)": eager_kernel("kron")(general, spd),
        "qvr_cholesky(n)": eager_kernel("cholesky")(noisy),
        "qvr_solve(s, v)": eager_kernel("solve")(spd, v),
        "qvr_solve(g, b)": eager_kernel("solve")(general, b),
        "qvr_solve([g[i, :] for i in 1:4], b)": eager_kernel("solve")(general, b),
        "qvr_inverse(g)": eager_kernel("inverse")(general),
        "qvr_det(g)": eager_kernel("det")(general),
        "qvr_logdet_pd(n)": eager_kernel("logdet_pd")(noisy),
        "qvr_eigvalsh(n)": eager_kernel("eigvalsh")(noisy),
        "qvr_svdvals(r)": eager_kernel("svdvals")(deficient),
        "qvr_lstsq(r, w, 1e-10)": eager_kernel("lstsq")(deficient, w, 1e-10),
        "qvr_matrix_rank(r, 1e-10)": eager_kernel("matrix_rank")(deficient, 1e-10),
        "qvr_expm(g / 3)": eager_kernel("expm")(general / 3),
        "qvr_logm_spd(n)": eager_kernel("logm_spd")(noisy),
        "qvr_sqrtm_spd(n)": eager_kernel("sqrtm_spd")(noisy),
        "qvr_powm_spd(n, 0.3)": eager_kernel("powm_spd")(noisy, 0.3),
        "qvr_triangular_solve(n, b, 1, 0)": eager_kernel("triangular_solve")(
            noisy, b, lower=True
        ),
        "qvr_triangular_solve(n, v, 0, 1)": eager_kernel("triangular_solve")(
            noisy, v, lower=False, unit_diagonal=True
        ),
        "qvr_cholesky_solve(f, b, 1)": eager_kernel("cholesky_solve")(factor, b),
        "qvr_cholesky_solve(permutedims(f), v, 0)": eager_kernel("cholesky_solve")(
            factor.T.contiguous(), v, lower=False
        ),
        "qvr_matrix_power(g, 3)": eager_kernel("matrix_power")(general, n=3),
        "qvr_matrix_power(g, -2)": eager_kernel("matrix_power")(general, n=-2),
        'qvr_qr_q(t, "reduced")': _field("qr", 0, tall),
        'qvr_qr_r(t, "reduced")': _field("qr", 1, tall),
        'qvr_qr_q(t, "complete")': _field("qr", 0, tall, mode="complete"),
        'qvr_qr_r(t, "complete")': _field("qr", 1, tall, mode="complete"),
        # Singular vectors are fixed only up to sign, so the factors are
        # checked through the matrix they reconstruct.
        "qvr_svd_s(r, 0)": _field("svd", 0, deficient),
        "qvr_svd_u(t, 0) * Diagonal(qvr_svd_s(t, 0)) * qvr_svd_v(t, 0)'": tall,
        "qvr_svd_u(t, 1)' * qvr_svd_u(t, 1)": torch.eye(5, dtype=torch.float64),
        "qvr_slogdet_sign(g)": _field("slogdet", 1, general),
        "qvr_slogdet_logabs(g)": _field("slogdet", 0, general),
        "qvr_eigh_values(n)": _field("eigh", 0, noisy),
        "qvr_pinv(r, 1e-10, 0)": eager_kernel("pinv")(deficient, rtol=1e-10),
        "qvr_pinv(n, 1e-10, 1)": eager_kernel("pinv")(
            noisy, rtol=1e-10, hermitian=True
        ),
        "qvr_vector_norm(v, 2.0)": eager_kernel("vector_norm")(v),
        "qvr_vector_norm(v, -Inf)": eager_kernel("vector_norm")(v, ord="-inf"),
        "qvr_vector_norm(v, 0.5)": eager_kernel("vector_norm")(v, ord="0.5"),
        "qvr_vector_norm(v, 0.0)": eager_kernel("vector_norm")(v, ord="0"),
        **{
            f'qvr_matrix_norm(t, "{order}")': eager_kernel("matrix_norm")(
                tall, ord=order
            )
            for order in _ORDERS
        },
        **{
            f'qvr_cond(g, "{order}")': eager_kernel("cond")(general, ord=order)
            for order in _ORDERS
        },
    }
    source = _RUNTIME_TURING.read_text()
    helpers = source[source.index("# The dense linear-algebra builtins") :]
    script = "\n".join(
        [
            "using LinearAlgebra",
            helpers,
            f"g = {_julia_literal(general)}",
            f"s = {_julia_literal(spd)}",
            f"n = {_julia_literal(noisy)}",
            f"r = {_julia_literal(deficient)}",
            f"v = {_julia_literal(v)}",
            f"b = {_julia_literal(b)}",
            f"w = {_julia_literal(w)}",
            f"t = {_julia_literal(tall)}",
            f"f = {_julia_literal(factor)}",
            "flat(x::Number) = [Float64(x)]",
            "flat(x::AbstractVector) = Float64.(x)",
            "flat(x::AbstractMatrix) = Float64.(vec(permutedims(x)))",
            *(f'println(join(string.(flat({call})), ","))' for call in cases),
        ]
    )
    result = subprocess.run(
        [require_tool("julia"), "--startup-file=no", "--quiet", "-e", script],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert len(lines) == len(cases)
    for (call, expected), line in zip(cases.items(), lines, strict=True):
        got = torch.tensor([float(x) for x in line.split(",")], dtype=torch.float64)
        want = torch.as_tensor(expected, dtype=torch.float64).reshape(-1)
        torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10, msg=call)


#: The relative tolerance of a PyMC log joint against the reference
#: machine's: the matrices have condition numbers below 1e1 and the joints
#: are sums of a few dozen terms near 1e1, so the two agree to a few units
#: in the last place of the joint (measured at most 4).
_PYMC_RTOL = 2e-15


def _pymc_joints(
    source: str,
    replaced: dict[str, Callable[..., TensorVariable]] | None = None,
    edit: Callable[[str], str] | None = None,
) -> tuple[float, float]:
    """The PyMC log joint of a program and the reference machine's.

    ``replaced`` substitutes runtime helpers after the module is executed,
    and ``edit`` rewrites the rendered module before it is executed, each to
    prove the comparison rejects a wrong module.
    """
    namespace: dict[
        str, Callable[..., pymc.Model] | Callable[..., TensorVariable] | ModuleType
    ] = {
        "pymc": pymc,
        "np": np,
    }
    rendered = _rendered(transpile(parse(source), target="pymc"))
    exec(edit(rendered) if edit is not None else rendered, namespace)
    namespace.update(replaced or {})
    build = namespace["build_model"]
    assert callable(build)
    model = build(y=_Y.numpy(), left=_A.numpy(), v=_B.numpy())
    joint = float(model.compile_logp(jacobian=False)({"scale_log__": np.log(_S)}))
    reference = loads(source).run(
        "model",
        _host(_A),
        _host(_B),
        data={"y": _host(_Y)},
        sites={"scale": _S},
        seed=0,
    )
    assert reference.log_joint is not None
    return joint, float(reference.log_joint)


def _agrees(joints: tuple[float, float]) -> bool:
    """Whether a PyMC joint is the reference's to `_PYMC_RTOL`."""
    joint, reference = joints
    return abs(joint - reference) <= _PYMC_RTOL * abs(reference)


_COMPOSED = """
object Resp : FinSet 3

family Measurement : Type = Real

program model(left : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Resp -> Measurement
    let scale <- sample HalfNormal(scale=1.0)
    let covariance = scale * scale * left
    {body}
    observe y : Resp <- Normal(loc=m, scale=0.5)
    return y

export model
"""

_ORDERS = ("fro", "nuc", "1", "-1", "2", "-2", "inf", "-inf")

#: Programs calling the kernels PyMC computes by composing PyTensor functions
#: in its runtime file, each inside an expression.
_COMPOSED_BODIES = {
    "plain": "let m = scale * v",
    "adjoint_outer": "let m = matmul(adjoint(covariance), v) + matmul(outer(v, v), v)",
    "logdet_rank": (
        "let m = logdet_pd(covariance) * v + real(matrix_rank(covariance, 1e-10)) * v"
    ),
    "cholesky_solve": (
        "let m = cholesky_solve(cholesky(covariance), v)"
        " + cholesky_solve(transpose(cholesky(covariance)), v, lower=false)"
    ),
    "svd": (
        "let f = svd(covariance)\n"
        "    let m = f.s + matmul(f.u, matmul(diag(f.s), matmul(transpose(f.v), v)))"
    ),
    "svd_full": "let m = svd(covariance, full=true).s",
    "pinv": (
        "let m = matmul(pinv(covariance, 1e-10), v)"
        " + matmul(pinv(covariance, 1e-10, hermitian=true), v)"
    ),
    "lstsq": "let m = lstsq(covariance, v, 1e-10)",
    "spectral": (
        "let m = matmul(logm_spd(covariance), v) + matmul(sqrtm_spd(covariance), v)"
        " + matmul(powm_spd(covariance, scale), v)"
    ),
    "vector_norm": "let m = "
    + " + ".join(
        f'vector_norm(v, ord="{order}") * v'
        for order in ("2", "inf", "-inf", "0.5", "0")
    ),
    "matrix_norm": "let m = "
    + " + ".join(f'matrix_norm(covariance, ord="{order}") * v' for order in _ORDERS),
    "cond": "let m = "
    + " + ".join(f'cond(covariance, ord="{order}") * v' for order in _ORDERS),
    "nested": (
        "let m = scale * solve(covariance, v) + diagonal(inverse(covariance))"
        " + trace(transpose(covariance)) * v"
    ),
}


@pytest.mark.parametrize("name", sorted(_COMPOSED_BODIES))
def test_the_composed_pymc_kernels_score_as_the_reference_machine(name):
    joints = _pymc_joints(_COMPOSED.replace("{body}", _COMPOSED_BODIES[name]))
    assert _agrees(joints), joints


def test_the_comparison_rejects_a_helper_computing_another_norm():
    # The matrix-norm helper replaced by one that returns the Frobenius norm
    # whatever the order.
    joints = _pymc_joints(
        _COMPOSED.replace("{body}", _COMPOSED_BODIES["matrix_norm"]),
        replaced={
            "_qvr_linalg_matrix_norm": lambda a, ord="fro": pymc.pytensorf.pt.sqrt(
                pymc.pytensorf.pt.sum(a**2, axis=(-2, -1))
            )
        },
    )
    assert not _agrees(joints), joints


def test_the_comparison_rejects_a_single_precision_scale():
    # The observation's scale as a single-precision constant: its logarithm is
    # rounded to single precision, and each of the three observations carries
    # that rounding error into the joint.
    rendered_scale = "sigma=pymc.pytensorf.floatX(0.5)"
    source = _COMPOSED.replace("{body}", _COMPOSED_BODIES["plain"])
    assert rendered_scale in _rendered(transpile(parse(source), target="pymc"))
    joints = _pymc_joints(
        source, edit=lambda text: text.replace(rendered_scale, "sigma=np.float32(0.5)")
    )
    assert not _agrees(joints), joints
    rounding = float(np.float32(math.log(0.5))) - math.log(0.5)
    assert joints[0] - joints[1] == pytest.approx(-3 * rounding, rel=1e-6)


@pytest.mark.parametrize("policy", ["custom", "numpy+floatX"])
def test_the_rendered_literals_are_double_under_every_cast_policy(policy):
    # PyTensor's `custom` policy makes a Python float the narrowest float that
    # holds it exactly, and `numpy+floatX` makes it the working precision. The
    # rendered program is exact under both; its bare literal is not.
    rendered_scale = "sigma=pymc.pytensorf.floatX(0.5)"
    source = _COMPOSED.replace("{body}", _COMPOSED_BODIES["plain"])
    with pytensor.config.change_flags(cast_policy=policy):
        exact = _pymc_joints(source)
        bare = _pymc_joints(
            source, edit=lambda text: text.replace(rendered_scale, "sigma=0.5")
        )
    assert _agrees(exact), exact
    assert _agrees(bare) == (policy == "numpy+floatX"), bare


def _borrowed_names(source: str) -> list[str]:
    """The dotted PyMC names a module reads that another module only forwards.

    A name found by a module's ``__getattr__`` rather than in its namespace is
    one the package has moved elsewhere and forwards for a time.
    """
    borrowed: list[str] = []
    for node in ast.walk(ast.parse(source)):
        path: list[str] = []
        root: ast.expr | ast.AST = node
        while isinstance(root, ast.Attribute):
            path.insert(0, root.attr)
            root = root.value
        if not path or not isinstance(root, ast.Name) or root.id != "pymc":
            continue
        owner = pymc
        for name in path:
            if not isinstance(owner, ModuleType):
                break
            if name not in vars(owner):
                borrowed.append(".".join(("pymc", *path)))
                break
            owner = vars(owner)[name]
    return borrowed


def test_the_rendered_pymc_programs_read_no_forwarded_name():
    sources = [Path(runtime_pymc.__file__).read_text(encoding="utf-8")] + [
        _rendered(transpile(parse(_COMPOSED.replace("{body}", body)), target="pymc"))
        for body in _COMPOSED_BODIES.values()
    ]
    assert [_borrowed_names(source) for source in sources] == [[]] * len(sources)
    assert _borrowed_names("pymc.floatX(0.5)") == ["pymc.floatX"]


#: Every kernel called inside an expression, as a square table over one axis
#: computed from the sampled scale, so each call is bound to a name first.
_LIFTED = """
object Resp : FinSet 3

object Values : Real 1

program model(left : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Resp -> Values
    let scale <- sample HalfNormal(scale=1.0)
    let covariance = scale * scale * left
    let e = eigh(covariance)
    let d = slogdet(covariance)
    let f = svd(covariance)
    let q = qr(covariance, mode="complete")
    let records = e.values + diagonal(e.vectors) + d.sign * d.logabs * v + f.s + diagonal(f.u) + diagonal(f.v) + diagonal(q.q) + diagonal(q.r)
    let solves = triangular_solve(cholesky(covariance), v, lower=true) + triangular_solve(transpose(covariance), v, lower=false, unit_diagonal=true) + cholesky_solve(cholesky(covariance), v) + lstsq(covariance, v, 1e-10) + solve(covariance, v)
    let powers = diagonal(matrix_power(covariance, n=3)) + diagonal(matrix_power(covariance, n=-1)) + diagonal(pinv(covariance, 1e-10, hermitian=true)) + diagonal(powm_spd(covariance, 0.5)) + diagonal(logm_spd(covariance)) + diagonal(sqrtm_spd(covariance)) + diagonal(expm(covariance))
    let numbers = (vector_norm(v, ord="inf") + matrix_norm(covariance, ord="nuc") + cond(covariance, ord="-2") + logdet_pd(covariance) + det(covariance) + trace(adjoint(covariance)) + real(matrix_rank(covariance, 1e-10))) * v
    let shapes = diagonal(outer(v, v)) + diagonal(diag(v)) + diagonal(inverse(covariance)) + eigvalsh(covariance) + svdvals(covariance) + trace(kron(covariance, covariance)) * v
    let mu = records + solves + powers + numbers + shapes
    observe y : Resp <- Normal(loc=mu, scale=0.5)
    return y

export model
"""


def test_stan_binds_each_kernel_call_to_a_name_and_typechecks(tmp_path):
    rendered = _rendered(transpile(parse(_LIFTED), target="stan"))
    # A kernel call inside an expression is the whole value of a binding
    # the plan names after the binding it serves, and a record kernel's
    # fields are computed by functions of their own.
    for binding in (
        "solves_cholesky = qvr_cholesky(covariance)",
        "solves_triangular_solve_2 = qvr_triangular_solve(solves_cholesky_2,v,1,0)",
        "numbers_matrix_norm = qvr_matrix_norm(covariance,2)",
        "numbers_vector_norm = qvr_vector_norm(v,positive_infinity())",
        "e_values = qvr_eigh_values(covariance)",
        "q_r = qvr_qr_r(covariance,2)",
        "d_logabs = qvr_slogdet_logabs(covariance)",
    ):
        assert binding.replace(" ", "") in rendered.replace(" ", ""), binding
    path = tmp_path / "model.stan"
    path.write_text(rendered)
    result = subprocess.run(
        [require_tool("stanc"), "--info", str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_turing_binds_each_kernel_call_to_a_name_and_parses_as_julia():
    rendered = _rendered(transpile(parse(_LIFTED), target="turing"))
    compact = rendered.replace(" ", "")
    for binding in (
        "solves_cholesky=qvr_cholesky(covariance)",
        "e_vectors=qvr_eigh_vectors(covariance)",
        'q_q=qvr_qr_q(covariance,"complete")',
        "f_v=qvr_svd_v(covariance,0)",
    ):
        assert binding in compact, binding
    assert "@. qvr_" not in rendered
    result = subprocess.run(
        [
            require_tool("julia"),
            "--startup-file=no",
            "--quiet",
            "-e",
            "let src=read(stdin,String), pos=1; while pos<=ncodeunits(src); "
            "expr,pos=Meta.parse(src,pos;raise=true); expr===nothing && break; end; end",
        ],
        input=rendered.encode(),
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_stan_loops_over_a_square_table_with_a_counter_per_axis(tmp_path):
    source = _TRANSPILED.replace("{expr}", "covariance[0]").replace("{use}", "r * v")
    rendered = _rendered(transpile(parse(source), target="stan"))
    compact = rendered.replace(" ", "")
    assert "for(m_Resp_2in1:3)" in compact
    assert "covariance[m_Resp,m_Resp_2]=(scale*scale)*left[m_Resp,m_Resp_2]" in compact
    path = tmp_path / "model.stan"
    path.write_text(rendered)
    result = subprocess.run(
        [require_tool("stanc"), "--info", str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("target", ["stan", "turing"])
def test_a_kernel_call_inside_an_elementwise_expression_is_bound_first(target):
    source = _TRANSPILED.replace("{expr}", "det(left) * v").replace("{use}", "r")
    compact = _rendered(transpile(parse(source), target=target)).replace(" ", "")
    assert "r_det=qvr_det(left)" in compact


@pytest.mark.parametrize("target", ["stan", "turing", "pymc"])
def test_a_kernel_result_passed_to_an_unbatched_function_is_bound_first(target):
    source = _TRANSPILED.replace(
        "{expr}", "matrix_power(transpose(left), n=2)"
    ).replace("{use}", "matmul(r, v)")
    compact = _rendered(transpile(parse(source), target=target)).replace(" ", "")
    assert "r_transpose=" in compact


def test_the_lifted_calls_score_on_pymc_as_the_reference_machine():
    # Programs whose calls Stan and Turing bind to names first, executed where
    # the calls stay in place and where they are bound.
    for body in (
        "let m = det(covariance) * v",
        "let m = trace(transpose(covariance)) * v",
        "let m = matmul(matrix_power(transpose(covariance), n=2), v)",
    ):
        joints = _pymc_joints(_COMPOSED.replace("{body}", body))
        assert _agrees(joints), (body, joints)


@pytest.mark.parametrize("target", ["stan", "turing"])
def test_a_batched_operand_of_a_positional_helper_is_refused(target):
    source = """
object Resp : FinSet 3

object Values : Real 1

program model(batch : Real[Fin 2, Fin 3, Fin 3]) : Resp -> Values
    let scale <- sample HalfNormal(scale=1.0)
    let r = trace(batch)
    let mu = sum(r) * scale
    observe y : Resp <- Normal(loc=mu, scale=0.5)
    return y

export model
"""
    with pytest.raises(UnsupportedConstruct) as refusal:
        transpile(parse(source), target=target)
    assert any(
        "qvr_trace takes a of rank 2 with no leading batch axes, and the call "
        "passes one of rank 3" in kind
        for kind in refusal.value.kinds
    ), refusal.value.kinds


def _eigh_application(result_type: TypeExpr) -> TensorKernel:
    """An application of `eigh` to a 3 by 3 matrix, typed as given."""
    square = tensor_type(
        REAL, (IndexLiteral(value=3, sort=NAT), IndexLiteral(value=3, sort=NAT))
    )
    return TensorKernel(
        kernel="eigh",
        arguments=(Var(local=Local(name="a", type=square)),),
        options=(),
        result_type=result_type,
    )


def test_a_record_result_reads_its_fields_from_a_record_or_a_product():
    # A checked module types a record kernel's result as a record, and a
    # first-order module as the product of its fields in label order; both
    # give the fields' labels and types.
    values = tensor_type(REAL, (IndexLiteral(value=3, sort=NAT),))
    vectors = tensor_type(
        REAL, (IndexLiteral(value=3, sort=NAT), IndexLiteral(value=3, sort=NAT))
    )
    record = RecordType(
        row=TypeRow(
            fields=(
                RowField(label="vectors", type=vectors),
                RowField(label="values", type=values),
            )
        )
    )
    expected = (("values", values), ("vectors", vectors))
    assert _record_fields(_eigh_application(record)) == expected
    assert _record_fields(_eigh_application(product_type(values, vectors))) == expected
    with pytest.raises(TypeError, match="eigh returns the record"):
        _record_fields(_eigh_application(product_type(values, values, values)))
    with pytest.raises(TypeError, match="eigh returns the record"):
        _record_fields(_eigh_application(values))


@pytest.mark.parametrize("target", ["stan", "turing", "pymc", "pyro"])
def test_a_kernel_call_as_a_family_argument_is_bound_first(target):
    source = _COMPOSED.replace("{body}", "let m = v").replace(
        "loc=m", "loc=solve(covariance, v)"
    )
    compact = _rendered(transpile(parse(source), target=target)).replace(" ", "")
    assert "y_loc=" in compact


def test_a_kernel_family_argument_scores_on_pymc_as_the_reference_machine():
    source = _COMPOSED.replace("{body}", "let m = v").replace(
        "loc=m", "loc=solve(covariance, v)"
    )
    joints = _pymc_joints(source)
    assert _agrees(joints), joints


@pytest.mark.parametrize("target", ["stan", "turing"])
def test_a_kernel_call_reading_a_mapped_name_is_refused(target):
    # The call reads the map's parameter, which only the map binds, so it
    # cannot be bound to a name of its own before the expression.
    source = """
object Resp : FinSet 3

object Values : Real 1

program model(batch : Real[Fin 3, Fin 2, Fin 2]) : Resp -> Values
    let scale <- sample HalfNormal(scale=1.0)
    let mu = map([0, 1, 2], i -> det(batch[i])) * scale
    observe y : Resp <- Normal(loc=mu, scale=0.5)
    return y

export model
"""
    with pytest.raises(UnsupportedConstruct) as refusal:
        transpile(parse(source), target=target)
    assert any(
        f"let-expr:builtin:det: {target} computes 'det' whole, as the whole value "
        "of a binding, and the call reads a name its expression binds" in kind
        for kind in refusal.value.kinds
    ), refusal.value.kinds


_COMPLEX_OPERANDS = """
object Resp : FinSet 3

family Measurement : Type = Real

program model(left : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Resp -> Measurement
    let scale <- sample HalfNormal(scale=1.0)
    let z = complex(left, scale * transpose(left))
    let w = complex(v, scale * v)
    {body}
    observe y : Resp <- Normal(loc=mu, scale=0.5)
    return y

export model
"""

#: Calls on complex tables through the real embedding or native complex helpers.
_STAN_COMPLEX_BODIES = (
    "let mu = eigvalsh(z) + logdet_pd(z) * v",
    "let f = svd(z, full=true)\n"
    "    let mu = f.s + svdvals(z) + re(diagonal(f.u)) + re(diagonal(f.v))",
    "let mu = re(diagonal(pinv(z, 1e-10))) + re(diagonal(pinv(z, 1e-10, hermitian=true)))"
    " + re(lstsq(z, w, 1e-10)) + real(matrix_rank(z, 1e-10)) * v",
    'let mu = (vector_norm(w, ord="0.5") + matrix_norm(z, ord="nuc")'
    ' + matrix_norm(z, ord="-inf") + matrix_norm(z)) * v',
)


@pytest.mark.parametrize("body", _STAN_COMPLEX_BODIES)
def test_stan_spells_the_spectral_kernels_on_complex_tables(body, tmp_path):
    rendered = _rendered(
        transpile(parse(_COMPLEX_OPERANDS.replace("{body}", body)), target="stan")
    )
    path = tmp_path / "model.stan"
    path.write_text(rendered)
    result = subprocess.run(
        [require_tool("stanc"), "--info", str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


#: A call of each kernel Stan's library computes on real matrices only.
_STAN_REAL_ONLY = {
    "solve": "re(solve(z, w))",
    "inverse": "re(diagonal(inverse(z)))",
    "det": "re(det(z)) * v",
    "cholesky": "re(diagonal(cholesky(z)))",
    "cond": "cond(z) * v",
    "qr": "re(diagonal(qr(z).r))",
    "expm": "re(diagonal(expm(z)))",
    "matrix_power": "re(diagonal(matrix_power(z, n=2)))",
    "slogdet": "slogdet(z).logabs * v",
    "triangular_solve": "re(triangular_solve(z, w, lower=true))",
    "cholesky_solve": "re(cholesky_solve(z, w))",
    "eigh": "eigh(z).values",
    "logm_spd": "re(diagonal(logm_spd(z)))",
    "sqrtm_spd": "re(diagonal(sqrtm_spd(z)))",
    "powm_spd": "re(diagonal(powm_spd(z, 0.5)))",
}


def test_the_real_only_stan_helpers_are_the_declared_ones():
    declared = {
        name
        for name, spec in TENSOR_KERNELS.items()
        if spec.family == "linalg"
        and isinstance(spelling := spec.spelling("stan"), KernelNative)
        and spelling.real_operands
    }
    assert declared == set(_STAN_REAL_ONLY)


@pytest.mark.parametrize("name", sorted(_STAN_REAL_ONLY))
def test_stan_refuses_a_complex_operand_of_a_real_only_helper(name):
    source = _COMPLEX_OPERANDS.replace("{body}", f"let mu = {_STAN_REAL_ONLY[name]}")
    with pytest.raises(UnsupportedConstruct) as refusal:
        transpile(parse(source), target="stan")
    assert any(
        f"let-expr:builtin:{name}:" in kind
        and f"as the library computes {name!r} on real matrices only, and the "
        "call passes"
        in kind
        and "as a Complex tensor" in kind
        for kind in refusal.value.kinds
    ), refusal.value.kinds
    # Turing's helpers are generic over the field.
    transpile(parse(source), target="turing")
