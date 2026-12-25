"""Alternative parameterizations score as `torch.distributions` does on both paths.

A multivariate normal or a Wishart written with a covariance or a
precision matrix, and a Bernoulli, continuous Bernoulli, Binomial,
Geometric, or negative binomial written with logits, are each scored on the compiled runtime and
the reference machine against `torch.distributions` built with the same
parameterization in double precision. Each family's alternatives are
checked to be distinct (a precision read as a covariance, or logits read
as probabilities, scores another density), logits stay finite where the
probability they name rounds to zero or one, and a draw naming two
parameterizations is refused at the draw.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math

import pytest
import torch
import torch.distributions as D

from quivers.dsl import loads
from quivers.dsl.compiler import CompileError
from quivers.dsl.qiec_lowering import QiecDiagnosticError
from quivers.inference.trace import trace
from quivers.continuous._multivariate_student_t import MultivariateStudentT

type Host = float | int | list[float] | list[int] | list[list[float]]
"""A number, a vector, or a matrix as a case writes it."""

type Oracle = Callable[[Mapping[str, torch.Tensor]], torch.Tensor]
"""An independent computation of a case's joint, in double precision."""

_HEADER = (
    "object One : FinSet 1\nobject Two : FinSet 2\nobject Row : FinSet 4\n"
    "object D : Real 2\nobject Values : Real 1\nobject Integers : Int\n\n"
)

_COVARIANCE = [[1.0, 0.5], [0.5, 1.25]]
_PRECISION = [[1.25, -0.5], [-0.5, 1.0]]
_SCALE = [[2.0, 0.3], [0.3, 0.9]]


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


def _normal(value: torch.Tensor) -> torch.Tensor:
    """The standard normal log-density summed over a value's entries.

    Parameters
    ----------
    value : torch.Tensor
        The value.

    Returns
    -------
    torch.Tensor
        The summed log-density.
    """
    return D.Normal(_t(0.0), _t(1.0)).log_prob(_t(value)).sum()


#: Each case: its family and parameterization, the program, its data, its
#: site values, and the oracle.
_CASES: dict[str, tuple[str, str, str, dict[str, Host], dict[str, Host], Oracle]] = {
    "relaxed-bernoulli-logits": (
        "RelaxedBernoulli",
        "logits",
        "program p : One -> Values\n"
        "    observe y : Row <- RelaxedBernoulli(temperature=0.7,logits=0.4)\n"
        "    return y\n",
        {"y": [0.1, 0.3, 0.6, 0.8]},
        {},
        lambda s: D.RelaxedBernoulli(_t(0.7), logits=_t(0.4)).log_prob(s["y"]).sum(),
    ),
    "relaxed-onehot-logits": (
        "RelaxedOneHotCategorical",
        "logits",
        "program p : One -> D\n"
        "    observe y : Row <- RelaxedOneHotCategorical(temperature=0.7,logits=[0.4,-0.2]) [over=Two]\n"
        "    return y\n",
        {"y": [[0.1, 0.9], [0.3, 0.7], [0.6, 0.4], [0.8, 0.2]]},
        {},
        lambda s: (
            D.RelaxedOneHotCategorical(_t(0.7), logits=_t([0.4, -0.2]))
            .log_prob(s["y"])
            .sum()
        ),
    ),
    "onehot-logits": (
        "OneHotCategorical",
        "logits",
        "program p : One -> Integers\n"
        "    observe y : Row <- OneHotCategorical(logits=[0.4,-0.2]) [over=Two]\n"
        "    return y\n",
        {"y": [[1, 0], [0, 1], [0, 1], [1, 0]]},
        {},
        lambda s: D.OneHotCategorical(logits=_t([0.4, -0.2])).log_prob(s["y"]).sum(),
    ),
    "bernstein-hazard-log-rate": (
        "BernsteinHazard",
        "log_rate",
        "program p : One -> Values\n"
        "    observe y : Row <- BernsteinHazard(breaks=[0.0,1.0],controls=[[1.0]],log_rate=0.7)\n"
        "    return y\n",
        {"y": [0.0, 0.2, 1.3, 2.1]},
        {},
        lambda s: D.Exponential(_t(math.exp(0.7))).log_prob(s["y"]).sum(),
    ),
    "alr-reference": (
        "AdditiveLogRatioNormal",
        "reference",
        "object Component : FinSet 3\n"
        "program p(m:Real[Fin Two],l:Real[Fin Two, Fin Two]) : One -> Values\n"
        "    observe v : Row <- AdditiveLogRatioNormal(loc=m,scale_tril=l,reference=0) [over=Component]\n"
        "    return v\n",
        {
            "m": [0.2, -0.1],
            "l": [[0.7, 0.0], [0.2, 0.9]],
            "v": [[0.2, 0.3, 0.5], [0.6, 0.1, 0.3], [0.4, 0.4, 0.2], [0.1, 0.2, 0.7]],
        },
        {},
        lambda v: (
            D.MultivariateNormal(_t(v["m"]), scale_tril=_t(v["l"])).log_prob(
                _t(v["v"])[:, 1:].log() - _t(v["v"])[:, :1].log()
            )
            - _t(v["v"]).log().sum(-1)
        ).sum(),
    ),
    "multinomial-logits": (
        "Multinomial",
        "logits",
        "program p(q:Real[Fin Two]) : One -> Integers\n"
        "    observe y : Row <- Multinomial(total_count=7,logits=q) [over=Two]\n"
        "    return y\n",
        {"q": [0.3, -0.7], "y": [[1, 6], [2, 5], [0, 7], [6, 1]]},
        {},
        lambda s: D.Multinomial(7, logits=_t(s["q"])).log_prob(_t(s["y"])).sum(),
    ),
    "dirichlet-multinomial-concentration": (
        "DirichletMultinomial",
        "concentration",
        "program p(n:Int[Fin Row],alpha:Real[Fin Row, Fin Two]) : One -> Integers\n"
        "    observe y : Row <- DirichletMultinomial(total_count=n,concentration=alpha) [over=Two]\n"
        "    return y\n",
        {
            "n": [3, 0, 7, 4],
            "alpha": [[0.7, 1.3], [2.0, 0.5], [1.2, 2.1], [0.4, 0.8]],
            "y": [[1, 2], [0, 0], [2, 5], [4, 0]],
        },
        {},
        lambda s: (
            torch.lgamma(s["n"] + 1)
            - torch.lgamma(s["y"] + 1).sum(-1)
            + torch.lgamma(s["alpha"].sum(-1))
            - torch.lgamma(s["alpha"].sum(-1) + s["n"])
            + (torch.lgamma(s["alpha"] + s["y"]) - torch.lgamma(s["alpha"])).sum(-1)
        ).sum(),
    ),
    "com-poisson-log-rate": (
        "COMPoisson",
        "log_rate",
        "program p : One -> Integers\n"
        "    observe y : Row <- COMPoisson(log_rate=0.7,dispersion=1.3)\n"
        "    return y\n",
        {"y": [0, 1, 3, 2]},
        {},
        lambda s: (
            s["y"] * 0.7
            - 1.3 * torch.lgamma(s["y"] + 1)
            - torch.logsumexp(
                torch.arange(100, dtype=torch.double) * 0.7
                - 1.3 * torch.lgamma(torch.arange(100, dtype=torch.double) + 1),
                0,
            )
        ).sum(),
    ),
    "mvn-covariance-literal": (
        "MultivariateNormal",
        "covariance_matrix",
        "program p : One -> D\n"
        "    let m <- sample Normal(loc=0.0, scale=1.0) [over=Two]\n"
        f"    let v <- sample MultivariateNormal(loc=m, covariance_matrix={_COVARIANCE})\n"
        "    return v\n",
        {},
        {"m": [0.3, -0.2], "v": [0.9, 0.4]},
        lambda s: (
            _normal(s["m"])
            + D.MultivariateNormal(
                _t(s["m"]), covariance_matrix=_t(_COVARIANCE)
            ).log_prob(_t(s["v"]))
        ),
    ),
    "mvn-covariance-host": (
        "MultivariateNormal",
        "covariance_matrix",
        "program p : One -> D\n"
        "    let v <- sample MultivariateNormal(loc=m0, covariance_matrix=S)\n"
        "    return v\n",
        {"m0": [0.1, -0.3], "S": _COVARIANCE},
        {"v": [0.9, 0.4]},
        lambda s: D.MultivariateNormal(
            _t(s["m0"]), covariance_matrix=_t(s["S"])
        ).log_prob(_t(s["v"])),
    ),
    "mvn-precision-literal": (
        "MultivariateNormal",
        "precision_matrix",
        "program p : One -> D\n"
        "    let m <- sample Normal(loc=0.0, scale=1.0) [over=Two]\n"
        f"    let v <- sample MultivariateNormal(loc=m, precision_matrix={_PRECISION})\n"
        "    return v\n",
        {},
        {"m": [0.3, -0.2], "v": [0.9, 0.4]},
        lambda s: (
            _normal(s["m"])
            + D.MultivariateNormal(
                _t(s["m"]), precision_matrix=_t(_PRECISION)
            ).log_prob(_t(s["v"]))
        ),
    ),
    "mvn-precision-host": (
        "MultivariateNormal",
        "precision_matrix",
        "program p : One -> D\n"
        "    let v <- sample MultivariateNormal(loc=m0, precision_matrix=P)\n"
        "    observe y : Row <- MultivariateNormal(loc=v, precision_matrix=P) "
        "[over=Two]\n"
        "    return v\n",
        {
            "m0": [0.1, -0.3],
            "P": _PRECISION,
            "y": [[0.2, 0.1], [-0.5, 0.7], [1.1, 0.0], [0.3, -0.9]],
        },
        {"v": [0.9, 0.4]},
        lambda s: (
            D.MultivariateNormal(_t(s["m0"]), precision_matrix=_t(s["P"])).log_prob(
                _t(s["v"])
            )
            + D.MultivariateNormal(_t(s["v"]), precision_matrix=_t(s["P"]))
            .log_prob(_t(s["y"]))
            .sum()
        ),
    ),
    "wishart-covariance": (
        "Wishart",
        "covariance_matrix",
        "program p : One -> D\n"
        f"    let W <- sample Wishart(df=4.0, covariance_matrix={_COVARIANCE})\n"
        "    return W\n",
        {},
        {"W": _SCALE},
        lambda s: D.Wishart(_t(4.0), covariance_matrix=_t(_COVARIANCE)).log_prob(
            _t(s["W"])
        ),
    ),
    "wishart-precision": (
        "Wishart",
        "precision_matrix",
        "program p : One -> D\n"
        "    let W <- sample Wishart(df=4.0, precision_matrix=P)\n"
        "    return W\n",
        {"P": _PRECISION},
        {"W": _SCALE},
        lambda s: D.Wishart(_t(4.0), precision_matrix=_t(s["P"])).log_prob(_t(s["W"])),
    ),
    "bernoulli-logits": (
        "Bernoulli",
        "logits",
        "program p : One -> Values\n"
        "    let eta <- sample Normal(loc=0.0, scale=2.0)\n"
        "    observe y : Row <- Bernoulli(logits=eta)\n"
        "    return eta\n",
        {"y": [True, False, True, True]},
        {"eta": 0.7},
        lambda s: (
            D.Normal(_t(0.0), _t(2.0)).log_prob(_t(s["eta"]))
            + D.Bernoulli(logits=_t(s["eta"])).log_prob(_t(s["y"])).sum()
        ),
    ),
    "binomial-logits": (
        "Binomial",
        "logits",
        "program p : One -> Values\n"
        "    let eta <- sample Normal(loc=0.0, scale=2.0)\n"
        "    observe y : Row <- Binomial(total_count=10, logits=eta)\n"
        "    return eta\n",
        {"y": [3, 7, 5, 9]},
        {"eta": -0.4},
        lambda s: (
            D.Normal(_t(0.0), _t(2.0)).log_prob(_t(s["eta"]))
            + D.Binomial(10, logits=_t(s["eta"])).log_prob(_t(s["y"])).sum()
        ),
    ),
    "geometric-logits": (
        "Geometric",
        "logits",
        "program p : One -> Values\n"
        "    let eta <- sample Normal(loc=0.0, scale=2.0)\n"
        "    observe y : Row <- Geometric(logits=eta)\n"
        "    return eta\n",
        {"y": [0, 2, 5, 1]},
        {"eta": -0.6},
        lambda s: (
            D.Normal(_t(0.0), _t(2.0)).log_prob(_t(s["eta"]))
            + D.Geometric(logits=_t(s["eta"])).log_prob(_t(s["y"])).sum()
        ),
    ),
    "continuous-bernoulli-logits": (
        "ContinuousBernoulli",
        "logits",
        "program p : One -> Values\n"
        "    let eta <- sample Normal(loc=0.0, scale=2.0)\n"
        "    observe y : Row <- ContinuousBernoulli(logits=eta)\n"
        "    return eta\n",
        {"y": [0.1, 0.45, 0.8, 0.97]},
        {"eta": 1.3},
        lambda s: (
            D.Normal(_t(0.0), _t(2.0)).log_prob(_t(s["eta"]))
            + D.ContinuousBernoulli(logits=_t(s["eta"])).log_prob(_t(s["y"])).sum()
        ),
    ),
    "negative-binomial-logits": (
        "NegativeBinomial",
        "logits",
        "program p : One -> Values\n"
        "    let eta <- sample Normal(loc=0.0, scale=2.0)\n"
        "    observe y : Row <- NegativeBinomial(total_count=3.0, logits=eta)\n"
        "    return eta\n",
        {"y": [0, 4, 2, 7]},
        {"eta": 0.5},
        lambda s: (
            D.Normal(_t(0.0), _t(2.0)).log_prob(_t(s["eta"]))
            + D.NegativeBinomial(_t(3.0), logits=_t(s["eta"]))
            .log_prob(_t(s["y"]))
            .sum()
        ),
    ),
}


for _parameter, _matrix in (
    ("covariance_matrix", _COVARIANCE),
    ("precision_matrix", _PRECISION),
):
    _CASES["multivariate-student-" + _parameter] = (
        "MultivariateStudentT",
        _parameter,
        "program p:One->Values\n"
        f"    observe y:Row <- MultivariateStudentT(df=5.0,loc=[0.0,1.0],{_parameter}={_matrix!r}) [over=Two]\n"
        "    return y\n",
        {"y": [[0.2, -0.1], [0.5, 0.8], [1.3, 0.7], [-0.2, 1.8]]},
        {},
        lambda s: (
            MultivariateStudentT(
                _t(5.0), _t([0.0, 1.0]), covariance_matrix=_t(_COVARIANCE)
            )
            .log_prob(s["y"])
            .sum()
        ),
    )


# Both factor slots share the rectangular event proof and the same dense oracle.
for _axis in ("row", "col"):
    _row = (
        "row_scale_tril=[[1.2,0.0],[0.3,0.8]]"
        if _axis == "row"
        else "row_covariance=[[1.44,0.36],[0.36,0.73]]"
    )
    _col = (
        "col_scale_tril=[[0.7,0.0,0.0],[-0.2,1.1,0.0],[0.1,0.3,0.9]]"
        if _axis == "col"
        else "col_covariance=[[0.49,-0.14,0.07],[-0.14,1.25,0.31],[0.07,0.31,0.91]]"
    )
    _CASES["matrix-normal-" + _axis + "-factor"] = (
        "MatrixNormal",
        _axis + "_scale_tril",
        "object Col : FinSet 3\nprogram p : One -> Values\n"
        "    observe v : Row <- MatrixNormal(loc=[[0.0,0.0,0.0],[0.0,0.0,0.0]],"
        + _row
        + ","
        + _col
        + ") [over=[Two,Col]]\n"
        "    return v\n",
        {"v": [[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]] * 4},
        {},
        lambda s: (
            D.MultivariateNormal(
                torch.zeros(6, dtype=torch.double),
                covariance_matrix=torch.kron(
                    _t([[1.44, 0.36], [0.36, 0.73]]),
                    _t([[0.49, -0.14, 0.07], [-0.14, 1.25, 0.31], [0.07, 0.31, 0.91]]),
                ),
            )
            .log_prob(s["v"].flatten(-2))
            .sum()
        ),
    )


def _tensor(value: Host) -> torch.Tensor:
    """A value as the compiled runtime takes it: integers and Booleans as
    written, reals in single precision.

    Parameters
    ----------
    value : Host
        The value.

    Returns
    -------
    torch.Tensor
        The tensor.
    """
    tensor = torch.as_tensor(value)
    return tensor.float() if tensor.is_floating_point() else tensor


def _nested(value: Host) -> float | int | tuple[object, ...]:
    """A value as the reference machine's nested tuples.

    Parameters
    ----------
    value : Host
        The value.

    Returns
    -------
    float | int | tuple[object, ...]
        A number, or nested tuples of numbers.
    """
    if isinstance(value, list):
        return tuple(_nested(item) for item in value)
    return value


def _both_paths(case: str, sites: Mapping[str, Host]) -> tuple[float, float, float]:
    """The compiled runtime's, the reference machine's, and the oracle's joint.

    Parameters
    ----------
    case : str
        The case.
    sites : Mapping[str, Host]
        The site values to score at.

    Returns
    -------
    tuple[float, float, float]
        The three joints.
    """
    _, _, body, data, _, oracle = _CASES[case]
    program = loads(_HEADER + body + "export p\n")
    values = {name: _tensor(value) for name, value in {**data, **sites}.items()}
    compiled = float(program.morphism.log_joint(torch.zeros(1, 1), values).sum())
    reference = program.run(
        "p",
        data={name: _nested(value) for name, value in data.items()},
        sites={name: _nested(value) for name, value in sites.items()},
    ).log_joint
    exact = {name: _t(value) for name, value in {**data, **sites}.items()}
    return compiled, reference, float(oracle(exact))


@pytest.mark.parametrize("case", sorted(_CASES))
def test_both_paths_score_the_torch_density_of_the_written_parameterization(
    case: str,
) -> None:
    compiled, reference, expected = _both_paths(case, _CASES[case][4])
    assert compiled == pytest.approx(expected, rel=1e-5, abs=1e-5)
    assert reference == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("law", ["OneHotCategorical", "Multinomial"])
def test_a_constant_log_weight_fills_the_event_axis(law: str) -> None:
    arguments = "total_count=1," if law == "Multinomial" else ""
    source = (
        _HEADER + "program p : One -> Integers\n"
        f"    observe y : Row <- {law}({arguments}logits=0.0) [over=Two]\n"
        "    return y\nexport p\n"
    )
    program = loads(source)
    rows = ((0, 1), (1, 0), (0, 1), (0, 1))
    observed = {"y": torch.tensor(rows)}
    expected = -len(rows) * math.log(2)
    assert float(program.run("p", data={"y": rows}).log_joint) == pytest.approx(
        expected
    )
    assert float(
        program.morphism.log_joint(torch.zeros(1, 1), observed).sum()
    ) == pytest.approx(expected)


#: The case each alternative is told apart from: the same values read
#: under the canonical parameterization score another density.
_MISREAD: dict[str, Oracle] = {
    "mvn-precision-literal": lambda s: (
        _normal(s["m"])
        + D.MultivariateNormal(_t(s["m"]), covariance_matrix=_t(_PRECISION)).log_prob(
            _t(s["v"])
        )
    ),
    "wishart-precision": lambda s: D.Wishart(
        _t(4.0), covariance_matrix=_t(s["P"])
    ).log_prob(_t(s["W"])),
    "bernoulli-logits": lambda s: (
        D.Normal(_t(0.0), _t(2.0)).log_prob(_t(s["eta"]))
        + D.Bernoulli(probs=_t(s["eta"])).log_prob(_t(s["y"])).sum()
    ),
    "binomial-logits": lambda s: (
        D.Normal(_t(0.0), _t(2.0)).log_prob(_t(s["eta"]))
        + D.Binomial(10, probs=torch.sigmoid(-_t(s["eta"]))).log_prob(_t(s["y"])).sum()
    ),
    "continuous-bernoulli-logits": lambda s: (
        D.Normal(_t(0.0), _t(2.0)).log_prob(_t(s["eta"]))
        + D.ContinuousBernoulli(probs=torch.sigmoid(-_t(s["eta"])))
        .log_prob(_t(s["y"]))
        .sum()
    ),
}


@pytest.mark.parametrize("case", sorted(_MISREAD))
def test_a_misread_parameterization_scores_another_density(case: str) -> None:
    _, _, _, data, sites, _ = _CASES[case]
    compiled, reference, _ = _both_paths(case, sites)
    values = {name: _tensor(value) for name, value in {**data, **sites}.items()}
    wrong = float(_MISREAD[case](values))
    assert abs(compiled - wrong) > 1e-2
    assert abs(reference - wrong) > 1e-2


@pytest.mark.parametrize("eta", [-30.0, -12.0, 12.0, 30.0])
@pytest.mark.parametrize(
    "case",
    [
        "bernoulli-logits",
        "binomial-logits",
        "continuous-bernoulli-logits",
        "geometric-logits",
    ],
)
def test_logits_score_finitely_where_the_probability_rounds_off(
    case: str, eta: float
) -> None:
    # At |eta| = 30 the probability 1 / (1 + exp(-eta)) rounds to 0 or 1 in
    # float32, so its probability form would score -inf for some outcome.
    compiled, reference, expected = _both_paths(case, {"eta": eta})
    if case == "geometric-logits":
        # `torch.distributions.Geometric` scores through the probability
        # even in double precision, losing digits of log(1 - p) once the
        # logit passes about 20; the closed form in log space is exact.
        logit = _t(eta)
        counts = _t(_CASES[case][3]["y"])
        expected = float(
            D.Normal(_t(0.0), _t(2.0)).log_prob(logit)
            + (
                counts * -torch.nn.functional.softplus(logit)
                - torch.nn.functional.softplus(-logit)
            ).sum()
        )
    if case == "continuous-bernoulli-logits":
        # `torch.distributions.ContinuousBernoulli` forms its normalizer
        # from the probability even in double precision; in the logit the
        # normalizer is `l / tanh(l / 2)`, and the endpoint masses are
        # log-sigmoids.
        logit = _t(eta)
        points = _t(_CASES[case][3]["y"])
        expected = float(
            D.Normal(_t(0.0), _t(2.0)).log_prob(logit)
            + (
                points * torch.nn.functional.logsigmoid(logit)
                + (1.0 - points) * torch.nn.functional.logsigmoid(-logit)
                + torch.log(logit.abs() / torch.tanh(logit.abs() / 2.0))
            ).sum()
        )
    assert math.isfinite(compiled) and math.isfinite(reference)
    assert compiled == pytest.approx(expected, rel=1e-4)
    assert reference == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("case", sorted(_CASES))
def test_a_forward_draw_is_scored_at_its_own_density(case: str) -> None:
    _, _, body, data, _, _ = _CASES[case]
    program = loads(_HEADER + body + "export p\n")
    observed = {name: _tensor(value) for name, value in data.items()}
    torch.manual_seed(13)
    recorded = trace(program.morphism, torch.zeros(1, 1), observations=observed)
    values = {name: site.value for name, site in recorded.sites.items()}
    rescored = float(
        program.morphism.log_joint(torch.zeros(1, 1), {**observed, **values}).sum()
    )
    assert float(recorded.log_joint.sum()) == pytest.approx(rescored, rel=1e-5)


@pytest.mark.parametrize(
    ("family", "call"),
    [
        (
            "MultivariateNormal",
            f"MultivariateNormal(loc=[0.0, 0.0], scale_tril={_COVARIANCE}, "
            f"precision_matrix={_PRECISION}) [over=Two]",
        ),
        ("Bernoulli", "Bernoulli(probs=0.3, logits=0.2)"),
        ("Binomial", "Binomial(total_count=4, probs=0.3, logits=0.2)"),
    ],
)
def test_two_parameterizations_in_one_draw_are_refused_at_the_draw(
    family: str, call: str
) -> None:
    source = (
        _HEADER
        + f"program p : One -> Values\n    let v <- sample {call}\n    return v\nexport p\n"
    )
    with pytest.raises((QiecDiagnosticError, CompileError)) as caught:
        _ = loads(source).qiec
    message = str(caught.value)
    assert ":9:" in message or "line 9" in message
    assert f"family {family!r} requires exactly one complete parameter schema" in (
        message
    )
