"""Alternative parameterizations score one joint on every target.

A multivariate normal or a Wishart written with a covariance or a
precision matrix, and a Bernoulli, continuous Bernoulli, Binomial,
Geometric, or negative binomial written with logits, are each scored on the compiled runtime and
the reference machine, both pinned to `torch.distributions` built with the
same parameterization in double precision, and on every target that
renders the fixture: natively where the target's library has the
parameterization, with a literal precision matrix inverted into the
covariance where it has not. Every other target refuses the fixture under
a stated kind, and every alternative the surface accepts has a fixture
here.
"""

from __future__ import annotations

from tests.transpile.fixtures._capabilities import PARAMETERIZATION_REFUSALS

from collections.abc import Callable, Mapping
import math
import pathlib

import pytest
import torch
import torch.distributions as D

from quivers.dsl import loads
from quivers.dsl.family_schemas import family_parameterizations
from quivers.dsl.parser import parse
from quivers.qiec.families import FAMILIES
from quivers.transpile import UnsupportedConstruct, transpile
from tests.transpile import _docker, _equivalence
from tests.transpile.test_numeric_equivalence import _BACKENDS_WITH_IMAGES

type Host = float | int | list[float] | list[int] | list[list[float]]
"""A number, a vector, or a matrix."""

type Oracle = Callable[[Mapping[str, torch.Tensor]], torch.Tensor]
"""An independent computation of a fixture's joint, in double precision."""

_FIXTURES = pathlib.Path(__file__).parent / "fixtures"

_COVARIANCE = [[1.0, 0.5], [0.5, 1.25]]
_PRECISION = [[1.25, -0.5], [-0.5, 1.0]]


def _t(value: torch.Tensor | Host) -> torch.Tensor:
    """A value as a float64 tensor.

    Parameters
    ----------
    value : torch.Tensor | Host
        The value.

    Returns
    -------
    torch.Tensor
        The value in double precision.
    """
    return torch.as_tensor(value, dtype=torch.float64)


def _multivariate_student_oracle(value: torch.Tensor | Host) -> torch.Tensor:
    """Score the fixed two-dimensional law using its independent dense formula.

    Parameters
    ----------
    value : torch.Tensor or Host
        Three vector observations in the fixture's original order.

    Returns
    -------
    torch.Tensor
        Joint density with one shared radial Student variable per event.
    """
    delta = _t(value) - _t([0.0, 1.0])
    covariance = _t(_COVARIANCE)
    quadratic = (delta * (delta @ torch.linalg.inv(covariance))).sum(-1)
    constant = math.lgamma(3.5) - math.lgamma(2.5) - math.log(5 * math.pi)
    return (
        constant
        - 0.5 * torch.linalg.slogdet(covariance)[1]
        - 3.5 * torch.log1p(quadratic / 5)
    ).sum()


def _eta(v: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return D.Normal(_t(0.0), _t(2.0)).log_prob(_t(v["eta"]))


def _mean(v: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return D.Normal(_t(0.0), _t(1.0)).log_prob(_t(v["m"])).sum()


_ETAS: list[dict[str, Host]] = [{"eta": -1.3}, {"eta": 0.4}, {"eta": 2.2}]
_MEANS: list[dict[str, Host]] = [
    {"m": [0.5, -1.0], "v": [0.3, 0.4]},
    {"m": [-0.2, 1.5], "v": [-1.0, 2.5]},
    {"m": [1.0, 0.25], "v": [1.2, -0.7]},
]
_SIGMAS: list[dict[str, Host]] = [
    {"sigma": [[2.0, 0.3], [0.3, 1.0]]},
    {"sigma": [[1.0, 0.5], [0.5, 1.25]]},
    {"sigma": [[4.0, -1.0], [-1.0, 3.0]]},
]


def _segmented_student_oracle(
    value: torch.Tensor | Host, scale: list[list[float]], final_variance: float
) -> torch.Tensor:
    """Score observed coordinates 0 and 2 together, then restart at 3.

    Parameters
    ----------
    value : torch.Tensor or Host
        Observations, including the masked coordinate 1.
    scale : list[list[float]]
        Student scale matrix of coordinates 0 and 2.
    final_variance : float
        Squared scale of the new segment's only observation.

    Returns
    -------
    torch.Tensor
        The sum of the two independent Student log densities.
    """
    z = _t(value)
    matrix = _t(scale)
    observed = z[[0, 2]]
    quadratic = observed @ torch.linalg.solve(matrix, observed)
    # At df=5 and dimension=2 the gamma ratio is 5/2.
    first = (
        -math.log(2.0 * math.pi)
        - 0.5 * matrix.logdet()
        - 3.5 * torch.log1p(quadratic / 5.0)
    )
    return first + D.StudentT(_t(5.0), scale=_t(math.sqrt(final_variance))).log_prob(
        z[3]
    )


#: Each case: the family and parameter it covers, its fixture, its data,
#: its points, and its oracle.
_CASES: dict[
    str,
    tuple[
        str, str | tuple[str, ...], str, dict[str, Host], list[dict[str, Host]], Oracle
    ],
] = {
    "intrinsic-gaussian-markov": (
        "GaussianMarkov",
        "null_space",
        "steps/observe_intrinsic_gaussian_markov",
        {"z": [0.3, -0.3]},
        [{"m": -0.2}, {"m": 0.4}],
        # The path Laplacian has eigenvalue two on the sum-zero axis.
        lambda v: (
            _mean(v)
            + D.Normal(math.sqrt(2.0) * _t(v["m"]), 1.0 / math.sqrt(2.0)).log_prob(
                math.sqrt(2.0) * _t(v["z"])[0]
            )
        ),
    ),
    "constrained-gaussian-markov": (
        "GaussianMarkov",
        ("constraint_matrix", "constraint_value"),
        "steps/observe_constrained_gaussian_markov",
        {"z": [0.25, 0.3]},
        [{"m": -0.2}, {"m": 0.4}],
        # Fixing the first coordinate leaves the independent second one.
        lambda v: _mean(v) + D.Normal(_t(v["m"]), 0.5).log_prob(_t(v["z"])[1]),
    ),
    "arma-series-optional": (
        "ArmaSeries",
        ("ar", "ma", "white", "observed", "first", "df"),
        "steps/observe_arma_series_optional",
        {"z": [0.4, 6.0, -0.2, 0.9]},
        [{}],
        # ARMA variance 7/4 plus white variance 1/4, and lag-two scale 9/16.
        lambda v: _segmented_student_oracle(
            v["z"], [[2.0, 0.5625], [0.5625, 2.0]], 2.0
        ),
    ),
    "covariance-series-optional": (
        "CovarianceSeries",
        ("observed", "first", "df"),
        "steps/observe_covariance_series_optional",
        {"z": [0.4, 6.0, -0.2, 0.9]},
        [{}],
        lambda v: _segmented_student_oracle(v["z"], [[1.0, 0.4], [0.4, 1.5]], 0.75),
    ),
    "sar-series-optional": (
        "SarSeries",
        ("observed", "df"),
        "steps/observe_sar_series_optional",
        {"z": [6.0, 0.4]},
        [{}],
        lambda v: D.StudentT(
            _t(5.0), scale=_t(0.5 * math.sqrt(1.0 + 0.25**2) / (1.0 - 0.25**2))
        ).log_prob(_t(v["z"])[1]),
    ),
    "relaxed-bernoulli-logits": (
        "RelaxedBernoulli",
        "logits",
        "steps/observe_relaxed_bernoulli_logits",
        {"u": [0.1, 0.45, 0.8, 0.97]},
        _ETAS,
        lambda v: (
            _eta(v)
            + D.RelaxedBernoulli(_t(0.7), logits=_t(v["eta"]))
            .log_prob(_t(v["u"]))
            .sum()
        ),
    ),
    "onehot-categorical-logits": (
        "OneHotCategorical",
        "logits",
        "steps/observe_onehot_categorical_logits",
        {"v": [[1, 0, 0], [0, 0, 1], [0, 1, 0]]},
        [{}],
        lambda v: (
            D.OneHotCategorical(logits=_t([0.2, -0.4, 0.7])).log_prob(_t(v["v"])).sum()
        ),
    ),
    "relaxed-onehot-logits": (
        "RelaxedOneHotCategorical",
        "logits",
        "steps/observe_relaxed_onehot_logits",
        {"v": [[0.2, 0.3, 0.5], [0.6, 0.1, 0.3], [0.4, 0.4, 0.2]]},
        [{}],
        lambda v: (
            D.RelaxedOneHotCategorical(_t(0.7), logits=_t([0.2, -0.4, 0.7]))
            .log_prob(_t(v["v"]))
            .sum()
        ),
    ),
    "bernstein-hazard-log-rate": (
        "BernsteinHazard",
        "log_rate",
        "steps/observe_bernstein_hazard_log_rate",
        {"t": [0.0, 0.4, 1.0, 2.7]},
        _ETAS,
        lambda v: (
            _eta(v) + D.Exponential(_t(v["eta"]).exp()).log_prob(_t(v["t"])).sum()
        ),
    ),
    "multinomial-logits": (
        "Multinomial",
        "logits",
        "steps/observe_multinomial_logits",
        {"y": [[1, 2, 2], [0, 1, 4], [3, 2, 0]]},
        [{}],
        lambda v: (
            D.Multinomial(5, logits=_t([0.2, -0.3, 0.7])).log_prob(_t(v["y"])).sum()
        ),
    ),
    "dirichlet-multinomial": (
        "DirichletMultinomial",
        "concentration",
        "steps/observe_dirichlet_multinomial",
        {"y": [[1, 2, 2], [0, 1, 4], [3, 2, 0]]},
        [{}],
        lambda v: (
            torch.lgamma(_t(6.0))
            - torch.lgamma(_t(v["y"]) + 1).sum(-1)
            + torch.lgamma(_t(4.0))
            - torch.lgamma(_t(9.0))
            + (
                torch.lgamma(_t([0.7, 1.3, 2.0]) + _t(v["y"]))
                - torch.lgamma(_t([0.7, 1.3, 2.0]))
            ).sum(-1)
        ).sum(),
    ),
    "com-poisson-log-rate": (
        "COMPoisson",
        "log_rate",
        "steps/observe_com_poisson_log_rate",
        {"y": [0, 2, 4]},
        [{}],
        lambda v: (
            _t(v["y"]) * 0.7
            - 1.3 * torch.lgamma(_t(v["y"]) + 1)
            - torch.logsumexp(
                torch.arange(100, dtype=torch.double) * 0.7
                - 1.3 * torch.lgamma(torch.arange(100, dtype=torch.double) + 1),
                0,
            )
        ).sum(),
    ),
    "alr-reference": (
        "AdditiveLogRatioNormal",
        "reference",
        "steps/observe_alr_reference",
        {"v": [[0.2, 0.3, 0.5], [0.6, 0.1, 0.3], [0.4, 0.4, 0.2]]},
        [{}],
        lambda v: (
            D.MultivariateNormal(
                _t([0.2, -0.1]), scale_tril=_t([[0.7, 0.0], [0.2, 0.9]])
            ).log_prob(_t(v["v"])[:, 1:].log() - _t(v["v"])[:, :1].log())
            - _t(v["v"]).log().sum(-1)
        ).sum(),
    ),
    "multivariate-student-factor": (
        "MultivariateStudentT",
        "scale_tril",
        "steps/observe_multivariate_student_factor",
        {"v": [[0.2, 0.3], [0.6, -0.1], [-0.4, 0.7]]},
        [{}],
        lambda v: _multivariate_student_oracle(v["v"]),
    ),
    "multivariate-student-covariance": (
        "MultivariateStudentT",
        "covariance_matrix",
        "steps/observe_multivariate_student_covariance",
        {"v": [[0.2, 0.3], [0.6, -0.1], [-0.4, 0.7]]},
        [{}],
        lambda v: _multivariate_student_oracle(v["v"]),
    ),
    "multivariate-student-precision": (
        "MultivariateStudentT",
        "precision_matrix",
        "steps/observe_multivariate_student_precision",
        {"v": [[0.2, 0.3], [0.6, -0.1], [-0.4, 0.7]]},
        [{}],
        lambda v: _multivariate_student_oracle(v["v"]),
    ),
    "mvn-covariance": (
        "MultivariateNormal",
        "covariance_matrix",
        "steps/sample_mvn_covariance",
        {},
        _MEANS,
        lambda v: (
            _mean(v)
            + D.MultivariateNormal(
                _t(v["m"]), covariance_matrix=_t(_COVARIANCE)
            ).log_prob(_t(v["v"]))
        ),
    ),
    "mvn-precision": (
        "MultivariateNormal",
        "precision_matrix",
        "steps/sample_mvn_precision",
        {},
        _MEANS,
        lambda v: (
            _mean(v)
            + D.MultivariateNormal(
                _t(v["m"]), precision_matrix=_t(_PRECISION)
            ).log_prob(_t(v["v"]))
        ),
    ),
    "wishart-covariance": (
        "Wishart",
        "covariance_matrix",
        "steps/sample_wishart_covariance",
        {},
        _SIGMAS,
        lambda v: D.Wishart(_t(4.0), covariance_matrix=_t(_COVARIANCE)).log_prob(
            _t(v["sigma"])
        ),
    ),
    "wishart-precision": (
        "Wishart",
        "precision_matrix",
        "steps/sample_wishart_precision",
        {},
        _SIGMAS,
        lambda v: D.Wishart(_t(4.0), precision_matrix=_t(_PRECISION)).log_prob(
            _t(v["sigma"])
        ),
    ),
    "bernoulli-logits": (
        "Bernoulli",
        "logits",
        "steps/observe_bernoulli_logits",
        {"y": [1, 0, 1, 1]},
        _ETAS,
        lambda v: _eta(v) + D.Bernoulli(logits=_t(v["eta"])).log_prob(_t(v["y"])).sum(),
    ),
    "binomial-logits": (
        "Binomial",
        "logits",
        "steps/observe_binomial_logits",
        {"y": [3, 7, 5, 9]},
        _ETAS,
        lambda v: (
            _eta(v) + D.Binomial(10, logits=_t(v["eta"])).log_prob(_t(v["y"])).sum()
        ),
    ),
    "continuous-bernoulli-logits": (
        "ContinuousBernoulli",
        "logits",
        "steps/observe_continuous_bernoulli_logits",
        {"u": [0.1, 0.45, 0.8, 0.97]},
        _ETAS,
        lambda v: (
            _eta(v)
            + D.ContinuousBernoulli(logits=_t(v["eta"])).log_prob(_t(v["u"])).sum()
        ),
    ),
    "geometric-logits": (
        "Geometric",
        "logits",
        "steps/observe_geometric_logits",
        {"y": [0, 2, 5, 1]},
        _ETAS,
        lambda v: _eta(v) + D.Geometric(logits=_t(v["eta"])).log_prob(_t(v["y"])).sum(),
    ),
    "negative-binomial-logits": (
        "NegativeBinomial",
        "logits",
        "steps/observe_negative_binomial_logits",
        {"y": [0, 4, 2, 7]},
        _ETAS,
        lambda v: (
            _eta(v)
            + D.NegativeBinomial(_t(3.0), logits=_t(v["eta"]))
            .log_prob(_t(v["y"]))
            .sum()
        ),
    ),
}


for _axis in ("row", "col"):
    _CASES["matrix-normal-" + _axis + "-factor"] = (
        "MatrixNormal",
        _axis + "_scale_tril",
        "steps/observe_matrix_normal_" + _axis + "_factor",
        {"v": [[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]] * 3},
        _ETAS,
        lambda v: (
            _eta(v)
            + D.MultivariateNormal(
                torch.zeros(6, dtype=torch.double),
                covariance_matrix=torch.kron(
                    _t([[1.44, 0.36], [0.36, 0.73]]),
                    _t([[0.49, -0.14, 0.07], [-0.14, 1.25, 0.31], [0.07, 0.31, 0.91]]),
                ),
            )
            .log_prob(_t(v["v"]).flatten(-2))
            .sum()
        ),
    )

_INTEGERS = frozenset({"y"})

_EVERY_TARGET: tuple[str, ...] = (
    "bugs",
    "church",
    "edward2",
    "gen",
    "jags",
    "numpyro",
    "pymc",
    "pyro",
    "stan",
    "turing",
    "webppl",
)

_UNSPELLED_FAMILY_PREFIX = {
    "jags": "no-target-name:",
    "numpyro": "no-target-name:",
    "stan": "no-stan-target:",
    "webppl": "no-webppl-target:",
}


def _logits_refused(fixture: str, family: str, targets: tuple[str, ...]) -> dict:
    """The refusal of logits on each target that has no logit spelling.

    Parameters
    ----------
    fixture : str
        The fixture.
    family : str
        The family.
    targets : tuple[str, ...]
        The targets that refuse.

    Returns
    -------
    dict
        The refusals keyed by fixture and target.
    """
    return {(fixture, target): f"family:{family}:logits" for target in targets}


#: The refusals each target states for a fixture it cannot render.
_REFUSED: dict[tuple[str, str], str] = {
    **{
        (fixture, target): f"family:{_UNSPELLED_FAMILY_PREFIX.get(target, '')}{family}"
        for fixture, family in (
            ("steps/observe_intrinsic_gaussian_markov", "GaussianMarkov"),
            ("steps/observe_constrained_gaussian_markov", "GaussianMarkov"),
            ("steps/observe_arma_series_optional", "ArmaSeries"),
            ("steps/observe_covariance_series_optional", "CovarianceSeries"),
            ("steps/observe_sar_series_optional", "SarSeries"),
        )
        for target in _EVERY_TARGET
    },
    ("steps/sample_mvn_covariance", "bugs"): "arg:matrix-literal",
    ("steps/sample_mvn_covariance", "church"): "arg:matrix-literal",
    ("steps/sample_mvn_covariance", "jags"): (
        "family:MultivariateNormal:non-ref-covariance"
    ),
    ("steps/sample_mvn_precision", "bugs"): "arg:matrix-literal",
    ("steps/sample_mvn_precision", "church"): "arg:matrix-literal",
    ("steps/sample_mvn_precision", "jags"): "arg:matrix-literal",
    **{
        (fixture, target): kind
        for fixture in (
            "steps/sample_wishart_covariance",
            "steps/sample_wishart_precision",
        )
        for target, kind in (
            ("bugs", "arg:matrix-literal"),
            ("jags", "arg:matrix-literal"),
            ("church", "family:Wishart"),
            ("edward2", "family:Wishart"),
            ("gen", "family:Wishart"),
            ("webppl", "family:no-webppl-target:Wishart"),
        )
    },
    **_logits_refused(
        "steps/observe_bernoulli_logits",
        "Bernoulli",
        ("bugs",),
    ),
    **_logits_refused(
        "steps/observe_binomial_logits",
        "Binomial",
        ("bugs", "church", "gen", "jags", "webppl"),
    ),
    **_logits_refused(
        "steps/observe_continuous_bernoulli_logits",
        "ContinuousBernoulli",
        _EVERY_TARGET,
    ),
    **_logits_refused(
        "steps/observe_geometric_logits",
        "Geometric",
        ("bugs", "church", "gen", "jags", "pymc", "stan", "turing", "webppl"),
    ),
    **_logits_refused(
        "steps/observe_negative_binomial_logits",
        "NegativeBinomial",
        (
            "bugs",
            "church",
            "gen",
            "jags",
            "numpyro",
            "pymc",
            "stan",
            "turing",
            "webppl",
        ),
    ),
}

# Shared expected cells keep construct and numerical matrices consistent.
_REFUSED.update(PARAMETERIZATION_REFUSALS)

_TARGETS: tuple[str, ...] = tuple(sorted(_BACKENDS_WITH_IMAGES))

#: Cells a target renders that this module's container probes do not reach,
#: each with the test that scores it against the reference joint.
_SCORED_ELSEWHERE: dict[tuple[str, str], str] = {
    ("steps/observe_bernoulli_logits", "church"): (
        "tests/transpile/test_bernoulli_logits_numeric.py"
        "::test_church_scores_the_reference_joint"
    ),
}

#: The complex-value fixtures use the tensor and reference complex oracles.
_COMPLEX_SURFACE_FIXTURES = {
    ("ComplexNormal", "scale_tril"): (
        "tests/transpile/test_complex_laws.py",
        "test_complex_normal_draws_score_as_the_runtime_does",
    ),
    ("ComplexNormal", "pseudo_covariance"): (
        "tests/transpile/test_complex_laws.py",
        "test_complex_normal_draws_score_as_the_runtime_does",
    ),
    ("ComplexWishart", "scale_tril"): (
        "tests/continuous/test_complex_families.py",
        "test_programs_score_complex_draws_in_both_runtimes",
    ),
}


def _source(fixture: str) -> str:
    """A fixture's QVR source.

    Parameters
    ----------
    fixture : str
        ``<category>/<stem>``.

    Returns
    -------
    str
        The source text.
    """
    return (_FIXTURES / f"{fixture}.qvr").read_text()


def _tensor(name: str, value: Host) -> torch.Tensor:
    """A value as the compiled runtime takes it.

    Parameters
    ----------
    name : str
        Its name, which decides integer against real.
    value : Host
        The value.

    Returns
    -------
    torch.Tensor
        The tensor.
    """
    return torch.as_tensor(
        value, dtype=torch.long if name in _INTEGERS else torch.float32
    )


def _nested(value: Host, boolean: bool) -> float | int | bool | tuple[object, ...]:
    """A value as the reference machine's nested tuples.

    Parameters
    ----------
    value : Host
        The value.
    boolean : bool
        Whether its entries are the Booleans a Bernoulli draws.

    Returns
    -------
    float | int | bool | tuple[object, ...]
        A number, or nested tuples of numbers.
    """
    if isinstance(value, list):
        return tuple(_nested(item, boolean) for item in value)
    return bool(value) if boolean else value


def _reference(case: str) -> list[float]:
    """The joint at each point, agreed by both execution paths.

    Parameters
    ----------
    case : str
        The case.

    Returns
    -------
    list[float]
        The reference machine's joint at each point, equal to the
        compiled runtime's and to the oracle.
    """
    family, _, fixture, data, points, oracle = _CASES[case]
    program = loads(_source(fixture))
    (entry,) = program.entry_points()
    densities: list[float] = []
    for point in points:
        values = {
            name: _tensor(name, value) for name, value in {**data, **point}.items()
        }
        expected = float(oracle({**data, **point}))
        compiled = float(program.morphism.log_joint(torch.zeros(1, 1), values).sum())
        assert compiled == pytest.approx(expected, rel=1e-5)
        run = program.run(
            entry.name,
            data={
                name: _nested(value, family == "Bernoulli")
                for name, value in data.items()
            },
            sites={name: _nested(value, False) for name, value in point.items()},
        )
        assert run.log_joint == pytest.approx(expected, rel=1e-9)
        densities.append(run.log_joint)
    return densities


def _flat(value: Host) -> Host:
    """A value flattened in row-major order.

    Parameters
    ----------
    value : Host
        The value.

    Returns
    -------
    Host
        A number, or the flat list of its entries.
    """
    tensor = torch.as_tensor(value, dtype=torch.float64)
    return tensor.item() if tensor.dim() == 0 else tensor.reshape(-1).tolist()


@pytest.mark.parametrize("case", sorted(_CASES))
def test_both_execution_paths_score_the_independent_joint(case: str) -> None:
    assert len(_reference(case)) == len(_CASES[case][4])


@pytest.mark.parametrize(
    ("case", "backend"),
    [
        (case, backend)
        for case in sorted(_CASES)
        for backend in _TARGETS
        if (_CASES[case][2], backend) not in _REFUSED
    ],
)
def test_target_scores_the_reference_joint(
    case: str, backend: str, scratch: pathlib.Path
) -> None:
    _, _, fixture, data, points, _ = _CASES[case]
    image, ext, script_name = _BACKENDS_WITH_IMAGES[backend]
    if not _docker.image_available(image):
        raise RuntimeError(f"docker image {image!r} not available")
    source = transpile(parse(_source(fixture)), target=backend)
    script = pathlib.Path(__file__).parent / "probes" / "_scripts" / script_name
    shapes = {
        name: list(torch.as_tensor(value).shape)
        for name, value in {**data, **points[0]}.items()
    }
    raw = _docker.run_probe(
        image=image,
        script=script,
        source=source,
        source_ext=ext,
        points=[
            {
                "params": {name: _flat(value) for name, value in point.items()},
                "data": {
                    name: [int(item) for item in value]
                    if isinstance(value, list) and name in _INTEGERS
                    else _flat(value)
                    for name, value in data.items()
                },
            }
            for point in points
        ],
        scratch=scratch / case / backend,
        shapes=shapes,
        # A matrix site is typed `float32` so Pyro scores it in the dtype of
        # the model's literal matrix; every other probe reads `float32` as a
        # float.
        dtypes={
            name: "int"
            if name in _INTEGERS
            else "float32"
            if len(shapes[name]) >= 2
            else "float"
            for name in shapes
        },
    )
    _equivalence.assert_log_density_match(
        _reference(case),
        [float(value) for value in raw["log_densities"]],
        atol=_equivalence.adaptive_atol(n_obs=math.prod(shapes.get("y", [1]))),
        context=f"{backend}@{case}",
    )


@pytest.mark.parametrize(("fixture", "backend"), sorted(_REFUSED))
def test_target_refuses_under_its_kind(fixture: str, backend: str) -> None:
    with pytest.raises(UnsupportedConstruct) as caught:
        transpile(parse(_source(fixture)), target=backend)
    expected = _REFUSED[(fixture, backend)]
    assert any(kind.startswith(expected) for kind in caught.value.kinds), (
        caught.value.kinds
    )


def test_every_target_renders_or_refuses_every_fixture() -> None:
    for _, _, fixture, _, _, _ in _CASES.values():
        for target in _EVERY_TARGET:
            if (fixture, target) not in _REFUSED:
                assert target in _TARGETS or (fixture, target) in _SCORED_ELSEWHERE, (
                    fixture,
                    target,
                )
                transpile(parse(_source(fixture)), target=target)


def test_every_surface_alternative_has_a_fixture() -> None:
    covered = {
        (family, parameter)
        for family, parameters, *_ in _CASES.values()
        for parameter in ((parameters,) if isinstance(parameters, str) else parameters)
    }
    for (family, parameter), (fixture, test) in _COMPLEX_SURFACE_FIXTURES.items():
        source = (pathlib.Path(__file__).parents[2] / fixture).read_text()
        assert f"def {test}(" in source
        assert any(
            f"sample {family}(" in line and f"{parameter}=" in line
            for line in source.splitlines()
        )
        covered.add((family, parameter))
    for record in FAMILIES.values():
        schemas = family_parameterizations(record.name, record.parameter_names)
        if len(schemas) < 2 or record.compositional or record.name == "Categorical":
            continue
        for schema in schemas[1:]:
            for parameter in set(schema) - set(schemas[0]):
                assert (record.name, parameter) in covered, (record.name, parameter)


def test_cells_scored_elsewhere_name_a_test_that_exists() -> None:
    for (fixture, target), node in _SCORED_ELSEWHERE.items():
        path, _, name = node.partition("::")
        text = (pathlib.Path(__file__).parents[2] / path).read_text()
        assert f"def {name}(" in text, node
        assert fixture in text, (fixture, node)
        assert (fixture, target) not in _REFUSED
