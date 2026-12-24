"""Learned kernels whose heads the family registry derives.

A bare ``~ Family`` kernel morphism learns its family's parameters from
each input. Each test compiles a parameterless kernel draw and an
observation and evaluates the joint three ways: on the compiled runtime,
on the reference machine, and by an oracle that applies the documented
head layout to the network's weights with NumPy and scores the value with
SciPy. A family whose required parameters are integer structure is
refused with a diagnostic that states the constraint.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pyro
import pytest
import torch
from scipy import special, stats

from quivers.continuous.param_source import LinearSource
from quivers.dsl import loads
from quivers.dsl.parser import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.transpile import transpile

#: The lift a ``softplus`` head adds.
LIFT = 1e-7

#: Two float64 evaluations of one joint agree to this relative error.
MACHINE_RTOL = 1e-12

#: The oracle, which evaluates in another order, agrees to this error.
ORACLE_RTOL = 1e-9

INPUT = np.array([0.3, -0.7])


def _softplus(value: np.ndarray | float) -> np.ndarray:
    """The softplus the heads apply, lifted.

    Parameters
    ----------
    value : numpy.ndarray or float
        Raw rows.

    Returns
    -------
    numpy.ndarray
        ``log(1 + exp(value)) + LIFT``.
    """
    return np.logaddexp(0.0, value) + LIFT


def _factor(packed: np.ndarray, size: int) -> np.ndarray:
    """A lower Cholesky factor from its packed rows.

    Parameters
    ----------
    packed : numpy.ndarray
        ``size (size + 1) / 2`` raw rows, the triangle row by row.
    size : int
        The factor's order.

    Returns
    -------
    numpy.ndarray
        The factor, its diagonal under the lifted softplus.
    """
    factor = np.zeros((size, size))
    position = 0
    for i in range(size):
        for j in range(i + 1):
            factor[i, j] = _softplus(packed[position]) if i == j else packed[position]
            position += 1
    return factor


def _group_laplace(raw: np.ndarray, value: np.ndarray) -> float:
    """GroupLaplace: loc then one scale."""
    d = value.size
    loc, scale = raw[:d], _softplus(raw[d])
    radius = float(np.linalg.norm(value - loc))
    sphere = math.log(2.0) + 0.5 * d * math.log(math.pi) - special.gammaln(0.5 * d)
    return -radius / scale - (d * math.log(scale) + special.gammaln(d) + sphere)


def _low_rank(raw: np.ndarray, value: np.ndarray) -> float:
    """LowRankMVN: loc, a rank-two factor row by row, then a diagonal."""
    d = value.size
    loc = raw[:d]
    factor = raw[d : d + 2 * d].reshape(d, 2)
    diagonal = _softplus(raw[3 * d : 4 * d])
    covariance = factor @ factor.T + np.diag(diagonal)
    return float(stats.multivariate_normal(loc, covariance).logpdf(value))


def _arma(raw: np.ndarray, value: np.ndarray) -> float:
    """ArmaSeries: loc, the innovation scale, one partial autocorrelation."""
    n = value.size
    loc, scale, phi = raw[:n], _softplus(raw[n]), math.tanh(raw[n + 1])
    lags = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    covariance = scale**2 * phi**lags / (1.0 - phi**2)
    return float(stats.multivariate_normal(loc, covariance).logpdf(value))


def _covariance_series(raw: np.ndarray, value: np.ndarray) -> float:
    """CovarianceSeries: loc, then a packed factor of the covariance."""
    n = value.size
    factor = _factor(raw[n:], n)
    return float(stats.multivariate_normal(raw[:n], factor @ factor.T).logpdf(value))


def _student(raw: np.ndarray, value: np.ndarray) -> float:
    """MultivariateStudentT: loc, a packed scale factor, then df."""
    d = value.size
    rows = d * (d + 1) // 2
    factor = _factor(raw[d : d + rows], d)
    df = float(_softplus(raw[d + rows]))
    return float(stats.multivariate_t(raw[:d], factor @ factor.T, df=df).logpdf(value))


def _mvn(raw: np.ndarray, value: np.ndarray) -> float:
    """MultivariateNormal: loc, then a packed scale factor."""
    d = value.size
    factor = _factor(raw[d:], d)
    return float(stats.multivariate_normal(raw[:d], factor @ factor.T).logpdf(value))


def _dirichlet(raw: np.ndarray, value: np.ndarray) -> float:
    """Dirichlet: a concentration under the softplus shifted by 0.1."""
    concentration = np.logaddexp(0.0, raw) + 0.1
    return float(stats.dirichlet(concentration).logpdf(value))


#: Per family: the codomain's width, the raw rows the network outputs, the
#: oracle, and a point of the support.
CASES: dict[
    str, tuple[int, int, Callable[[np.ndarray, np.ndarray], float], list[float]]
] = {
    "GroupLaplace": (3, 4, _group_laplace, [0.4, -1.1, 0.8]),
    "LowRankMVN": (3, 12, _low_rank, [0.4, -1.1, 0.8]),
    "ArmaSeries": (4, 6, _arma, [0.4, -1.1, 0.8, 0.2]),
    "CovarianceSeries": (3, 9, _covariance_series, [0.4, -1.1, 0.8]),
    "MultivariateStudentT": (3, 10, _student, [0.4, -1.1, 0.8]),
    "MultivariateNormal": (3, 9, _mvn, [0.4, -1.1, 0.8]),
    "Dirichlet": (3, 3, _dirichlet, [0.2, 0.5, 0.3]),
}


def _source(family: str, width: int, verb: str) -> str:
    """A program drawing or observing through a bare kernel.

    Parameters
    ----------
    family : str
        The kernel's family.
    width : int
        The codomain's real width.
    verb : str
        ``sample`` or ``observe``.

    Returns
    -------
    str
        QVR text.
    """
    step = "let y <- sample k" if verb == "sample" else "observe y <- k"
    return (
        "object U : Real 2\n"
        f"object Obs : Real {width}\n"
        f"morphism k : U -> Obs [role=kernel] ~ {family}\n"
        "program model : U -> Obs\n"
        f"    {step}\n"
        "    return y\n"
        "export model\n"
    )


def _linear(program: torch.nn.Module) -> torch.nn.Linear:
    """The kernel's parameter map.

    Parameters
    ----------
    program : torch.nn.Module
        The compiled program.

    Returns
    -------
    torch.nn.Linear
        The one linear parameter source's map.
    """
    (source,) = (
        module for module in program.modules() if isinstance(module, LinearSource)
    )
    return source.linear


def _joints(family: str, verb: str) -> tuple[float, float, float, int]:
    """One joint on the compiled runtime, the reference machine and the oracle.

    Parameters
    ----------
    family : str
        The family.
    verb : str
        ``sample`` or ``observe``.

    Returns
    -------
    tuple[float, float, float, int]
        The compiled, reference and oracle log joints, and the height of
        the compiled parameter map.
    """
    width, _, oracle, point = CASES[family]
    torch.manual_seed(0)
    program = loads(_source(family, width, verb))
    program.morphism.double()
    linear = _linear(program)
    x = torch.tensor(INPUT[None, :], dtype=torch.float64)
    y = torch.tensor([point], dtype=torch.float64)
    compiled = float(program.morphism.log_joint(x, {"y": y})[0])
    weight = linear.weight.detach().double().numpy()
    bias = linear.bias.detach().double().numpy()
    data: dict[str, tuple[float, ...] | tuple[tuple[float, ...], ...]] = {
        "u": tuple(float(value) for value in INPUT),
        "k_param_weight": tuple(tuple(float(v) for v in row) for row in weight),
        "k_param_bias": tuple(float(value) for value in bias),
    }
    # A sampled site is given as a site; an observation is an input.
    sites = {"y": tuple(point)} if verb == "sample" else {}
    if verb == "observe":
        data["y"] = tuple(point)
    run = program.run("model", data=data, sites=sites)
    raw = weight @ INPUT + bias
    return compiled, float(run.log_joint), oracle(raw, np.array(point)), weight.shape[0]


@pytest.mark.parametrize("verb", ["sample", "observe"])
@pytest.mark.parametrize("family", sorted(CASES))
def test_learned_kernel_agrees_on_both_machines_and_the_oracle(
    family: str, verb: str
) -> None:
    """Both machines read the registry's heads and score the oracle's joint."""
    compiled, reference, oracle, rows = _joints(family, verb)
    assert rows == CASES[family][1]
    assert math.isfinite(oracle)
    assert reference == pytest.approx(compiled, rel=MACHINE_RTOL, abs=MACHINE_RTOL)
    assert compiled == pytest.approx(oracle, rel=ORACLE_RTOL, abs=ORACLE_RTOL)


def test_oracle_rejects_a_misread_head() -> None:
    """The oracle tells a head read under another transform apart."""
    compiled, _, _, _ = _joints("GroupLaplace", "sample")
    width, _, _, point = CASES["GroupLaplace"]
    torch.manual_seed(0)
    program = loads(_source("GroupLaplace", width, "sample"))
    linear = _linear(program)
    raw = (
        linear.weight.detach().double().numpy() @ INPUT
        + linear.bias.detach().double().numpy()
    )
    misread = raw.copy()
    misread[width] = math.log(math.expm1(math.exp(raw[width])))
    assert compiled != pytest.approx(
        _group_laplace(misread, np.array(point)), rel=ORACLE_RTOL, abs=ORACLE_RTOL
    )


def _pyro_joint(text: str, family: str) -> float:
    """The joint the transpiled Pyro program scores at the oracle's point.

    Parameters
    ----------
    text : str
        The emitted Pyro source.
    family : str
        The family, whose case fixes the point.

    Returns
    -------
    float
        The log joint of the conditioned trace.
    """
    width, _, _, point = CASES[family]
    torch.manual_seed(0)
    program = loads(_source(family, width, "sample"))
    linear = _linear(program)
    namespace: dict[str, object] = {}
    exec(text, namespace)  # noqa: S102 - emitted source under test
    model = namespace["model"]
    assert callable(model)
    conditioned = pyro.poutine.condition(
        model, data={"y": torch.tensor(point, dtype=torch.float64)}
    )
    trace = pyro.poutine.trace(conditioned).get_trace(
        torch.tensor(INPUT, dtype=torch.float64),
        linear.weight.detach().double(),
        linear.bias.detach().double(),
    )
    return float(trace.log_prob_sum())


@pytest.mark.parametrize("family", ["MultivariateNormal", "LowRankMVN"])
def test_transpile_plan_reads_the_heads_both_machines_read(family: str) -> None:
    """The compiled runtime, the reference machine and Pyro score one joint."""
    compiled, reference, _, _ = _joints(family, "sample")
    width = CASES[family][0]
    text = transpile(parse(_source(family, width, "sample")), target="pyro").decode()
    emitted = _pyro_joint(text, family)
    assert reference == pytest.approx(compiled, rel=MACHINE_RTOL, abs=MACHINE_RTOL)
    assert emitted == pytest.approx(compiled, rel=MACHINE_RTOL, abs=MACHINE_RTOL)


def test_transpile_agreement_rejects_a_plan_that_misreads_a_head() -> None:
    """A plan reading the factor's diagonal raw fails the agreement."""
    compiled, _, _, _ = _joints("MultivariateNormal", "sample")
    text = transpile(
        parse(_source("MultivariateNormal", 3, "sample")), target="pyro"
    ).decode()
    assert "torch.nn.functional.softplus(" in text
    misread = text.replace("torch.nn.functional.softplus(", "torch.exp(")
    assert _pyro_joint(misread, "MultivariateNormal") != pytest.approx(
        compiled, rel=ORACLE_RTOL, abs=ORACLE_RTOL
    )


@pytest.mark.parametrize(
    ("family", "structure"),
    [
        ("GaussianMarkov", "the integer structure 'rows' and 'cols'"),
        ("SarSeries", "the integer structure 'rows' and 'cols'"),
    ],
)
def test_structure_families_are_refused(family: str, structure: str) -> None:
    """A family with required integer structure has no learned kernel."""
    with pytest.raises(QiecDiagnosticError) as raised:
        lower_qvr_to_qiec(parse(_source(family, 3, "sample")))
    assert (
        f"family {family!r} takes {structure}, which a learned kernel cannot "
        "produce" in str(raised.value)
    )


def test_a_count_family_is_refused_before_its_structure() -> None:
    """Binomial's samples are integers, which a coordinate space does not hold."""
    with pytest.raises(QiecDiagnosticError) as raised:
        lower_qvr_to_qiec(parse(_source("Binomial", 3, "sample")))
    assert "whose samples are Int values, at the coordinate space 'Obs'" in str(
        raised.value
    )
