"""Stan keeps Normal interval supports and log masses through lowering."""

from __future__ import annotations


import pytest
import torch

from quivers.continuous import TensorBackend
from quivers.dsl import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec import run_program
from quivers.transpile import UnsupportedConstruct, transpile
from tests.transpile._tools import find_tool, run_tool

_DOMAIN = "object Row : FinSet 3\nobject Values : Real 1\n"


def _stan(steps: str, *, parameters: str = "location : Real") -> str:
    source = _DOMAIN + f"export program model({parameters}) : Row -> Values\n" + steps
    return transpile(parse(source), target="stan").decode()


def _stanc(rendered: str) -> None:
    binary = find_tool("stanc")
    assert binary is not None
    result = run_tool(
        [binary, "--info", "-"],
        input=rendered,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.requires_tool("stanc")
@pytest.mark.parametrize(
    "marginalize,centre,branches",
    [
        ("marginalize z <- Bernoulli(probs=0.4)", "select(z, location, 0.0)", 2),
        (
            "marginalize z : Row <- Categorical(probs=[0.2, 0.3, 0.5])",
            "location + real(int(z))",
            1,
        ),
    ],
)
def test_truncated_normal_scores_each_finite_branch(
    marginalize: str, centre: str, branches: int
) -> None:
    rendered = _stan(
        f"    {marginalize}\n"
        f"        let centre = {centre}\n"
        "        observe measured <- TruncatedNormal(mu=centre, sigma=1.0, "
        "low=0.0, high=1.0)\n"
        "    return location\n"
    )
    assert rendered.count("+= qvr_truncated_normal_lpdf(") == branches
    _stanc(rendered)


@pytest.mark.requires_tool("stanc")
def test_restricted_normal_product_scores_one_normalized_density_per_row() -> None:
    rendered = _stan(
        "    observe measured : Row <- Restrict("
        "base=Normal(loc=location, scale=1.0), low=0.5)\n"
        "    return measured\n",
        parameters="location : Real[Fin 3]",
    )
    assert "qvr_truncated_normal_lpdf(measured[m_Row] | location[m_Row]" in rendered
    _stanc(rendered)


@pytest.mark.requires_tool("stanc")
def test_nested_restrictions_intersect_the_checked_bounds_before_normalizing() -> None:
    rendered = _stan(
        "    observe measured <- Normalize(base=Restrict(base=Restrict("
        "base=Normal(loc=0.0, scale=1.0), low=location), low=0.5, high=1.5))\n"
        "    return measured\n"
    )
    assert "fmax(location,0.5)" in rendered
    assert "qvr_truncated_normal_lpdf(measured | 0,1,measured_low,1.5)" in rendered
    _stanc(rendered)


@pytest.mark.requires_tool("stanc")
def test_log_mass_and_log_prob_lower_through_local_measure_names() -> None:
    rendered = _stan(
        "    let base = Normal(loc=location, scale=1.0)\n"
        "    let measure = Restrict(base=base, low=0.0, lower_closed=false)\n"
        "    let mass = weight_value(log_mass(measure))\n"
        "    score answer = weight_value(log_prob(measure, reading)) - mass\n"
        "    return reading\n",
        parameters="location : Real, reading : Real",
    )
    assert (
        "qvr_normal_interval_log_mass(location,1.0,0.0,positive_infinity())" in rendered
    )
    assert "qvr_normal_interval_log_density(reading,location,1.0,0.0," in rendered
    assert "(reading != 0.0)" in rendered
    _stanc(rendered)


@pytest.mark.requires_tool("stanc")
def test_truncated_score_and_authored_function_share_one_functions_block() -> None:
    source = (
        _DOMAIN
        + """define square(x : Real) : Real !{} =
    return x * x

export program model(reading : Real) : Row -> Values
    let raw <- sample Normal(loc=0.0, scale=1.0)
    let centre <- square(raw)
    let interval = TruncatedNormal(mu=centre, sigma=1.0, low=0.0, high=1.0)
    score density = weight_value(log_prob(interval, reading))
    return raw
"""
    )
    rendered = transpile(parse(source), target="stan").decode()
    assert rendered.count("functions {") == 1
    assert "qiec_square" in rendered
    assert "model {" in rendered and "qvr_normalized_log_mass(" in rendered
    _stanc(rendered)


def test_open_endpoint_draw_refusal_names_the_site() -> None:
    with pytest.raises(UnsupportedConstruct, match=r"draw at 'measured'.*closed"):
        _stan(
            "    observe measured <- Restrict("
            "base=Normal(loc=location, scale=1.0), low=0.5, lower_closed=false)\n"
            "    return measured\n"
        )


@pytest.mark.requires_tool("stanc")
def test_truncated_latent_uses_finite_literal_parameter_bounds() -> None:
    rendered = _stan(
        "    let measured <- sample Restrict("
        "base=Normal(loc=location, scale=1.0), low=3.0, high=4.0)\n"
        "    return measured\n"
    )
    assert "real <lower = 3 , upper = 4> measured;" in rendered
    _stanc(rendered)


def test_checked_truncated_normal_scores_and_differentiates_with_tensor_backend() -> (
    None
):
    source = (
        _DOMAIN
        + """export program model(location : Real) : Row -> Values
    observe measured <- TruncatedNormal(mu=location, sigma=1.0, low=0.0, high=1.0)
    return measured
"""
    )
    location = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    measured = torch.tensor(0.7, dtype=torch.float64)
    execution = run_program(
        lower_qvr_to_qiec(parse(source)),
        "model",
        data={"location": location, "measured": measured},
        sites={},
        distributions=TensorBackend(),
    )
    actual = execution.log_joint
    assert isinstance(actual, torch.Tensor)
    expected = (
        torch.distributions.Normal(location, 1.0).log_prob(measured)
        - (torch.special.ndtr(1.0 - location) - torch.special.ndtr(-location)).log()
    )
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    (actual_derivative,) = torch.autograd.grad(actual, location)
    (expected_derivative,) = torch.autograd.grad(expected, location)
    torch.testing.assert_close(
        actual_derivative, expected_derivative, rtol=1e-12, atol=1e-12
    )
    unsupported = run_program(
        lower_qvr_to_qiec(parse(source)),
        "model",
        data={"location": location, "measured": measured + 1.0},
        sites={},
        distributions=TensorBackend(),
    )
    assert isinstance(unsupported.log_joint, torch.Tensor)
    assert torch.isneginf(unsupported.log_joint)


@pytest.mark.requires_tool("stanc")
@pytest.mark.parametrize(
    "parameters,terms",
    [
        ("location : Real", "[location, location + 1.0]"),
        ("location : Real[Fin 3]", "location"),
        ("location : Real[Fin 3, Fin 3]", "location"),
    ],
)
def test_logsumexp_uses_native_last_axis_log_sum_exp(
    parameters: str, terms: str
) -> None:
    rendered = _stan(
        f"    let marginal = logsumexp({terms})\n    return marginal\n",
        parameters=parameters,
    )
    assert "log_sum_exp(" in rendered
    assert "logsumexp(" not in rendered
    if "Fin 3, Fin 3" in parameters:
        assert "log_sum_exp(location[m_" in rendered
    _stanc(rendered)


@pytest.mark.requires_tool("stanc")
def test_compiler_rejects_an_undeclared_model_variable():
    binary = find_tool("stanc")
    assert binary is not None
    result = run_tool(
        [binary, "--info", "-"],
        input="parameters {real x;} model {missing_value ~ std_normal();}",
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert "missing_value" in result.stderr
