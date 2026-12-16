"""Every transpile target emits the Gaussian-process law of the inline draw.

A ``GP(length_scale=l, amplitude=a, inputs=x)`` draw is the zero-mean
multivariate normal whose covariance is
``a^2 exp(-sum_d (x[i, d] - x[j, d])^2 / (2 l^2)) + J I``, with
``J`` = [`GAUSSIAN_PROCESS_JITTER`][quivers.qiec.families.GAUSSIAN_PROCESS_JITTER].
The plan builds one
[`IRArgKernel`][quivers.transpile.ir.IRArgKernel] from the draw's own
arguments; each target either writes that covariance, hyperparameters
and inputs rendered as ordinary arguments, or refuses through a declared
capability. The executable targets the test environment runs (Pyro,
PyMC, and Church through Chez Scheme) are scored against
[`GaussianProcess`][quivers.continuous._gaussian_process.GaussianProcess]
in float64.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Iterator

import numpy as np
import pymc
import pyro
import pyro.poutine
import pytensor.tensor as pt
import pytest
import torch

from quivers.continuous._gaussian_process import GaussianProcess
from quivers.dsl.parser import parse
from quivers.qiec.families import GAUSSIAN_PROCESS_JITTER
from quivers.qiec.tensor_kernels import KernelRefused, KernelSpelling, TensorKernelSpec
from quivers.transpile import UnsupportedConstruct, transpile
from quivers.transpile._entry import _emit_target, _prepare_target
from quivers.transpile.ir import (
    IRArgBroadcast,
    IRArgKernel,
    IRArgNumber,
    IRArgRef,
    IRObserve,
    IRProgram,
    IRSample,
)
from tests.transpile.probes._protocol import Point
from tests.transpile.probes.church import ChurchProbe

_FIXTURES = pathlib.Path(__file__).parent / "fixtures"

#: Five two-feature locations, a drawn length scale and an amplitude of 1.3.
_FEATURES = (_FIXTURES / "axes" / "gp_features.qvr").read_text()

#: Eight one-feature locations, unit hyperparameters.
_ONE_FEATURE = (_FIXTURES / "families" / "gp.qvr").read_text()

#: An observed draw at four one-feature locations.
_OBSERVED = """object Idx : FinSet 4
program prog(x : Real[Fin Idx], y : Real[Fin Idx]) : Idx -> Idx
    let ell <- sample LogNormal(loc=0.0, scale=0.5)
    observe y : Idx <- GP(length_scale=ell, amplitude=1.3, inputs=x)
    return y
export prog
"""

type Locations = list[list[float]] | list[float]
type Host = Locations | float

_LOCATIONS = [[0.0, 1.0], [0.5, -0.2], [1.5, 0.4], [-0.7, 0.3], [2.0, -1.0]]
_VALUES = [0.3, 0.8, -0.4, 0.1, -0.9]
_OBSERVED_LOCATIONS = [0.0, 0.5, 1.5, -0.7]
_OBSERVED_VALUES = [0.3, 0.8, -0.4, 0.1]

#: The length scales each executed program is scored at.
_LENGTH_SCALES = (0.45, 0.7, 1.6)

#: The float64 agreement every executed target must reach; the
#: covariances at these points have condition numbers below 25.
_TOLERANCE = 1e-12

_JITTER = repr(GAUSSIAN_PROCESS_JITTER)

#: The text each target writes for the two-feature fixture's covariance:
#: the amplitude, the sum over the features axis and the jitter. Targets
#: whose covariance is a runtime builder name it, and the builder's own
#: text (checked below) carries the feature sum.
_COVARIANCE_TEXT: dict[str, tuple[str, ...]] = {
    "numpyro": (
        "((1.3)**2)*jnp.exp(-0.5*jnp.sum((jnp.reshape(jnp.asarray(x),(5,1,2,))"
        "-jnp.reshape(jnp.asarray(x),(1,5,2,)))**2,axis=-1)/((ell)**2))"
        f"+{_JITTER}*jnp.eye(5)",
    ),
    "pyro": (
        "((1.3)**2)*torch.exp(-0.5*torch.sum((torch.reshape(torch.as_tensor(x),"
        "(5,1,2,))-torch.reshape(torch.as_tensor(x),(1,5,2,)))**2,dim=-1)"
        f"/((ell)**2))+{_JITTER}*torch.eye(5)",
    ),
    "pymc": (
        "((1.3)**2)*pymc.math.exp(-0.5*pymc.math.sum((pymc.math.reshape("
        "pymc.math.as_tensor(x),(5,1,2,))-pymc.math.reshape(pymc.math.as_tensor(x),"
        f"(1,5,2,)))**2,axis=-1)/((ell)**2))+{_JITTER}*pymc.math.eye(5)",
    ),
    "edward2": (
        "((1.3)**2)*tf.exp(-0.5*tf.reduce_sum((tf.reshape(tf.cast(x,tf.float32),"
        "(5,1,2,))-tf.reshape(tf.cast(x,tf.float32),(1,5,2,)))**2,axis=-1)"
        f"/((ell)**2))+{_JITTER}*tf.eye(5)",
    ),
    "stan": (
        "multi_normal_lpdf(f|rep_vector(0,5),gp_exp_quad_cov(qvr_gp_locations(x),"
        f"1.3,ell)+diag_matrix(rep_vector({_JITTER},5)))",
        "array[]vectorqvr_gp_locations(array[,]realx)",
    ),
    "turing": (
        f"f~MvNormal(fill(0,5),_qvr_rbf_kernel(x,ell,1.3,{_JITTER}))",
        "sum(abs2,view(X,i,:).-view(X,j,:))",
        "amplitude^2*exp(",
    ),
    "gen": (
        f"mvnormal(fill(0,5),_qvr_rbf_kernel(x,ell,1.3,{_JITTER}))",
        "sum(abs2,view(X,i,:).-view(X,j,:))",
        "amplitude^2*exp(",
    ),
    "webppl": (
        f"cov:Matrix(_qvr_rbf_kernel(x,ell,1.3,{_JITTER}))",
        "sum(map2(function(u,v){return(u-v)*(u-v);},a,b))",
        "amplitude*amplitude*Math.exp(",
    ),
    "church": (
        f"(multivariate-gaussian(make-list50)(qvr-rbf-kernelxell1.3{_JITTER}))",
        "(sum(map(lambda(uv)(*(-uv)(-uv)))ab))",
        "(*amplitudeamplitude(exp",
    ),
    "jags": (
        "gp_K1_f[m_i,m_j]<-(pow(1.3,2)*exp(((-0.5)*(pow(x[m_i,1]-x[m_j,1],2)"
        "+pow(x[m_i,2]-x[m_j,2],2)))/pow(ell,2)))"
        f"+(equals(m_i,m_j)*{_JITTER})",
        "f[1:5]~dmnorm.vcov(rep(0,5),gp_K1_f)",
    ),
}


def _dense(text: str) -> str:
    """Drop all whitespace so assertions ignore each printer's layout."""
    return "".join(text.split())


def _emit(source: str, target: str) -> str:
    """Transpile a QVR source to one target's text."""
    return transpile(parse(source), target=target).decode()


def _kernel(ir: IRProgram) -> IRArgKernel:
    """The one kernel argument a plan's GP site carries."""
    sites = [node for node in ir.body if isinstance(node, IRSample | IRObserve)]
    kernels = [
        arg for node in sites for arg in node.args if isinstance(arg, IRArgKernel)
    ]
    assert len(kernels) == 1, kernels
    return kernels[0]


@pytest.fixture
def float64() -> Iterator[None]:
    """Run a test with torch's default dtype at float64."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _reference(length_scale: float, locations: Locations, values: list[float]) -> float:
    """The GP log density at a point, from the torch distribution."""
    inputs = torch.tensor(locations, dtype=torch.float64)
    if inputs.dim() == 1:
        inputs = inputs.unsqueeze(-1)
    law = GaussianProcess(
        torch.tensor(length_scale, dtype=torch.float64),
        torch.tensor(1.3, dtype=torch.float64),
        inputs,
    )
    return float(law.log_prob(torch.tensor(values, dtype=torch.float64)))


def _lognormal(length_scale: float) -> float:
    """The length scale's prior log density, ``LogNormal(0, 0.5)``."""
    law = torch.distributions.LogNormal(
        torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.5, dtype=torch.float64)
    )
    return float(law.log_prob(torch.tensor(length_scale, dtype=torch.float64)))


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


def test_the_plan_builds_the_kernel_from_the_draws_arguments() -> None:
    ir = _prepare_target(parse(_FEATURES), "numpyro")
    kernel = _kernel(ir)
    assert kernel == IRArgKernel(
        kernel="rbf",
        length_scale=IRArgRef(name="ell"),
        amplitude=IRArgNumber(value=1.3),
        inputs=IRArgRef(name="x"),
        grid_size=5,
        features=2,
        jitter=GAUSSIAN_PROCESS_JITTER,
    )
    (site,) = [
        node for node in ir.body if isinstance(node, IRSample) and node.name == "f"
    ]
    assert site.arg_names == ("loc", "covariance_matrix")
    assert site.args[0] == IRArgBroadcast(
        value=IRArgNumber(value=0.0), target_shape=(5,)
    )


def test_a_vector_of_locations_is_read_as_one_feature_per_location() -> None:
    kernel = _kernel(_prepare_target(parse(_ONE_FEATURE), "pyro"))
    assert kernel.inputs == IRArgRef(name="x")
    assert (kernel.grid_size, kernel.features) == (8, 1)
    assert kernel.length_scale == IRArgNumber(value=1.0)
    assert kernel.amplitude == IRArgNumber(value=1.0)


def test_an_observed_draw_takes_its_event_axis_from_its_annotation() -> None:
    kernel = _kernel(_prepare_target(parse(_OBSERVED), "pymc"))
    assert (kernel.grid_size, kernel.features) == (4, 1)


# ---------------------------------------------------------------------------
# Emitted text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", sorted(_COVARIANCE_TEXT))
def test_each_target_writes_the_amplitude_the_feature_sum_and_the_jitter(
    target: str,
) -> None:
    emitted = _dense(_emit(_FEATURES, target))
    for text in _COVARIANCE_TEXT[target]:
        assert _dense(text) in emitted, (target, text)


@pytest.mark.parametrize("target", sorted(_COVARIANCE_TEXT))
def test_each_target_writes_an_observed_draw(target: str) -> None:
    emitted = _dense(_emit(_OBSERVED, target))
    assert "1.3" in emitted and _JITTER in emitted, target


def test_python_targets_read_one_feature_locations_as_a_column() -> None:
    emitted = _dense(_emit(_ONE_FEATURE, "numpyro"))
    assert "jnp.reshape(jnp.asarray(x),(8,1,1,))" in emitted
    assert "jnp.reshape(jnp.asarray(x),(1,8,1,))" in emitted


def test_jags_reads_one_feature_locations_by_one_subscript() -> None:
    emitted = _dense(_emit(_OBSERVED, "jags"))
    assert "pow(x[m_i]-x[m_j],2)" in emitted
    assert "y[1:4]~dmnorm.vcov(rep(0,4),gp_K1_y)" in emitted


# ---------------------------------------------------------------------------
# Executed log densities
# ---------------------------------------------------------------------------


def _pyro_joint(
    source: str, inputs: dict[str, Locations], values: dict[str, Host]
) -> float:
    """Score an emitted Pyro model at clamped latent values."""
    namespace = {}
    exec(_emit(source, "pyro"), namespace)
    model = pyro.condition(
        namespace["model"],
        data={name: torch.tensor(value) for name, value in values.items()},
    )
    trace = pyro.poutine.trace(model).get_trace(
        **{name: torch.tensor(value) for name, value in inputs.items()}
    )
    return float(trace.log_prob_sum())


def _pymc_site(
    source: str, inputs: dict[str, Locations], point: dict[str, Host], site: str
) -> float:
    """Score one site of an emitted PyMC model at a point."""
    namespace = {"pymc": pymc, "np": np, "pt": pt}
    exec(_emit(source, "pymc"), namespace)
    model = namespace["build_model"](
        **{name: np.asarray(value) for name, value in inputs.items()}
    )
    logp = model.compile_logp(vars=[model[site]], jacobian=False)
    return float(logp({name: np.asarray(value) for name, value in point.items()}))


@pytest.mark.usefixtures("float64")
@pytest.mark.parametrize("length_scale", _LENGTH_SCALES)
def test_pyro_scores_the_gp_draw(length_scale: float) -> None:
    joint = _pyro_joint(
        _FEATURES, {"x": _LOCATIONS}, {"ell": length_scale, "f": _VALUES}
    )
    expected = _reference(length_scale, _LOCATIONS, _VALUES) + _lognormal(length_scale)
    assert joint == pytest.approx(expected, rel=_TOLERANCE, abs=_TOLERANCE)


@pytest.mark.usefixtures("float64")
@pytest.mark.parametrize("length_scale", _LENGTH_SCALES)
def test_pyro_scores_an_observed_gp(length_scale: float) -> None:
    joint = _pyro_joint(
        _OBSERVED,
        {"x": _OBSERVED_LOCATIONS, "y": _OBSERVED_VALUES},
        {"ell": length_scale},
    )
    expected = _reference(
        length_scale, _OBSERVED_LOCATIONS, _OBSERVED_VALUES
    ) + _lognormal(length_scale)
    assert joint == pytest.approx(expected, rel=_TOLERANCE, abs=_TOLERANCE)


@pytest.mark.parametrize("length_scale", _LENGTH_SCALES)
def test_pymc_scores_the_gp_draw(length_scale: float) -> None:
    point = {"ell_log__": np.log(length_scale), "f": _VALUES}
    score = _pymc_site(_FEATURES, {"x": _LOCATIONS}, point, "f")
    expected = _reference(length_scale, _LOCATIONS, _VALUES)
    assert score == pytest.approx(expected, rel=_TOLERANCE, abs=_TOLERANCE)


@pytest.mark.parametrize("length_scale", _LENGTH_SCALES)
def test_pymc_scores_an_observed_gp(length_scale: float) -> None:
    score = _pymc_site(
        _OBSERVED,
        {"x": _OBSERVED_LOCATIONS, "y": _OBSERVED_VALUES},
        {"ell_log__": np.log(length_scale)},
        "y",
    )
    expected = _reference(length_scale, _OBSERVED_LOCATIONS, _OBSERVED_VALUES)
    assert score == pytest.approx(expected, rel=_TOLERANCE, abs=_TOLERANCE)


def test_church_scores_the_gp_draw(tmp_path: pathlib.Path) -> None:
    points = [
        Point(params={"ell": scale, "f": _VALUES}, data={"x": _LOCATIONS})
        for scale in _LENGTH_SCALES
    ]
    result = ChurchProbe().evaluate(
        transpile(parse(_FEATURES), target="church"),
        "gp_features",
        points,
        scratch=tmp_path,
    )
    expected = [
        _reference(scale, _LOCATIONS, _VALUES) + _lognormal(scale)
        for scale in _LENGTH_SCALES
    ]
    assert result.log_densities == pytest.approx(
        expected, rel=_TOLERANCE, abs=_TOLERANCE
    )


@pytest.mark.usefixtures("float64")
@pytest.mark.parametrize(
    ("original", "mutant"),
    [
        ("amplitude=1.3", "amplitude=1.0"),
        ("length_scale=ell", "length_scale=1.0"),
    ],
)
def test_the_executed_comparison_rejects_a_wrong_hyperparameter(
    original: str, mutant: str
) -> None:
    """A program scoring another covariance misses the pinned tolerance."""
    source = _FEATURES.replace(original, mutant)
    assert source != _FEATURES
    joint = _pyro_joint(source, {"x": _LOCATIONS}, {"ell": 0.7, "f": _VALUES})
    expected = _reference(0.7, _LOCATIONS, _VALUES) + _lognormal(0.7)
    assert abs(joint - expected) > 1e3 * _TOLERANCE


@pytest.mark.usefixtures("float64")
def test_the_executed_comparison_rejects_a_wrong_jitter() -> None:
    """The jitter is pinned: the emitted program with any other diagonal
    misses the tolerance."""
    emitted = _emit(_FEATURES, "pyro")
    assert emitted.count(_JITTER) == 1
    namespace = {}
    exec(emitted.replace(_JITTER, "1e-04"), namespace)
    model = pyro.condition(
        namespace["model"],
        data={"ell": torch.tensor(0.7), "f": torch.tensor(_VALUES)},
    )
    trace = pyro.poutine.trace(model).get_trace(x=torch.tensor(_LOCATIONS))
    expected = _reference(0.7, _LOCATIONS, _VALUES) + _lognormal(0.7)
    assert abs(float(trace.log_prob_sum()) - expected) > 1e3 * _TOLERANCE


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("source", [_FEATURES, _OBSERVED])
def test_bugs_writes_the_gp_through_the_inverse_of_its_covariance(
    source: str,
) -> None:
    """BUGS's ``dmnorm`` reads a precision, which BUGS computes from the
    bound covariance with its ``inverse`` function."""
    emitted = _dense(_emit(source, "bugs"))
    assert f"equals(m_i,m_j)*{_JITTER}" in emitted
    assert "inverse(gp_K1_" in emitted
    assert "dmnorm(" in emitted


def test_bugs_writes_every_feature_of_the_squared_distance() -> None:
    """The bound covariance sums the squared difference of each feature."""
    emitted = _dense(_emit(_FEATURES, "bugs"))
    assert "pow(x[m_i,1]-x[m_j,1],2)+pow(x[m_i,2]-x[m_j,2],2)" in emitted


def test_bugs_refuses_the_gp_without_a_declared_inverse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The BUGS rendering rests on the ``inverse`` kernel's declared
    spelling alone: with that spelling withdrawn the same program is
    refused, and the refusal names the kernel."""
    declared = TensorKernelSpec.spelling

    def spelling(self: TensorKernelSpec, target: str) -> KernelSpelling:
        if self.name == "inverse" and target == "bugs":
            return KernelRefused(reason="bugs declares no spelling of inverse")
        return declared(self, target)

    monkeypatch.setattr(TensorKernelSpec, "spelling", spelling)
    with pytest.raises(UnsupportedConstruct, match="inverse"):
        _emit(_FEATURES, "bugs")


#: Each target's render of a plan whose kernel is not the
#: squared-exponential one; every renderer refuses it by name.
_TARGETS = (
    "numpyro",
    "pyro",
    "pymc",
    "edward2",
    "stan",
    "turing",
    "gen",
    "webppl",
    "church",
    "jags",
    "bugs",
)


def _with_kernel(
    ir: IRProgram, kernel: Callable[[IRArgKernel], IRArgKernel]
) -> IRProgram:
    """The plan with each kernel argument rewritten."""
    body = tuple(
        node.with_(
            args=tuple(
                kernel(arg) if isinstance(arg, IRArgKernel) else arg
                for arg in node.args
            )
        )
        if isinstance(node, IRSample | IRObserve)
        else node
        for node in ir.body
    )
    return ir.with_(body=body)


@pytest.mark.parametrize("target", _TARGETS)
def test_every_target_refuses_a_kernel_it_does_not_spell(target: str) -> None:
    ir = _prepare_target(parse(_FEATURES), target)
    mutant = _with_kernel(ir, lambda arg: arg.with_(kernel="matern"))
    with pytest.raises(UnsupportedConstruct, match="matern"):
        _emit_target(mutant, target)


@pytest.mark.parametrize("target", ["bugs", "jags"])
def test_the_bugs_language_targets_refuse_unnamed_inputs(target: str) -> None:
    """A loop reads its locations by subscript, which these languages
    write only on a name."""
    ir = _prepare_target(parse(_FEATURES), target)
    mutant = _with_kernel(ir, lambda arg: arg.with_(inputs=IRArgNumber(value=0.0)))
    with pytest.raises(UnsupportedConstruct, match="subscripts only a named array"):
        _emit_target(mutant, target)
