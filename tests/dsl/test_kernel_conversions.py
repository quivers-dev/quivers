"""A kernel's draw converted to its codomain's elements.

`Bernoulli` is read at a set of two elements in ``Bool``'s order, and a
family of counts at real coordinates by the embedding of the integers. The
site holds the family's own value and the bound name the value converted.
An observation at the codomain is scored at its preimage, and a coordinate
that is no integer has density zero. A family is also read at an object of
one value of its own element type. Each density is compared with its closed
form on the reference machine and the compiled runtime, and with the values
recorded beside the other released fixtures where one was recorded.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch

from quivers._values import HeldValue
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl._codomain_readings import observed_through_reading
from quivers.dsl.compiler import Compiler
from quivers.dsl.parser import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.inference import trace
from quivers.qiec.elimination import nodes
from quivers.qiec.entries import HostValue
from quivers.qiec.program_runtime import run_program
from quivers.qiec.terms import PrimitiveApplication, Var
from quivers.transpile import transpile

_RECORDED = json.loads(
    (
        Path(__file__).parents[1]
        / "cli"
        / "fixtures"
        / "released-v0.97.0"
        / "kernel-readings.json"
    ).read_text()
)
_DOMAIN = (0.3, -0.2)
_WEIGHT = [[0.4, -0.3], [0.1, 0.2], [0.0, 0.5]]
_BIAS = [0.2, 0.0, -0.1]
_HEAD = "object In : Real 2\nobject V : Real 1\nobject Row : FinSet 2\n"


def _kernel(family: str, codomain: str) -> str:
    return _HEAD + f"object Out : {codomain}\nmorphism kernel : In -> Out ~ {family}\n"


def _draw(family: str, codomain: str) -> str:
    return (
        _kernel(family, codomain) + "program prog : In -> Out\n"
        "    let x <- sample kernel\n    return x\nexport prog\n"
    )


def _observation(family: str, codomain: str) -> str:
    return (
        _kernel(family, codomain) + "program prog : In -> V\n"
        "    observe y <- kernel\n    let r = 0.0\n    return r\nexport prog\n"
    )


def _maps(width: int) -> dict[str, HostValue]:
    return {
        "kernel_param_weight": tuple(tuple(row) for row in _WEIGHT[:width]),
        "kernel_param_bias": tuple(_BIAS[:width]),
    }


def _run(
    source: str, data: Mapping[str, HostValue], sites: Mapping[str, HostValue]
) -> tuple[HeldValue, float]:
    """The returned value and the log joint on the reference machine."""
    run = loads(source).run("prog", data=data, sites=sites, seed=0)
    assert run.log_joint is not None
    return run.value, float(run.log_joint)


def _raw(row: int) -> float:
    first, second = _WEIGHT[row]
    return first * _DOMAIN[0] + second * _DOMAIN[1] + _BIAS[row]


def _poisson(count: int, row: int) -> float:
    rate = math.log1p(math.exp(_raw(row))) + 1e-7
    return count * math.log(rate) - rate - math.lgamma(count + 1)


def _bernoulli(value: bool) -> float:
    signed = _raw(0) if value else -_raw(0)
    return -math.log1p(math.exp(-signed))


def _compiled(source: str, width: int, name: str, value: torch.Tensor) -> float:
    program = Compiler(parse(source)).compile()._morphism
    assert isinstance(program, MonadicProgram)
    with torch.no_grad():
        for label, parameter in program.named_parameters():
            if label.endswith("linear.weight"):
                parameter.copy_(torch.tensor(_WEIGHT[:width]))
            elif label.endswith("linear.bias"):
                parameter.copy_(torch.tensor(_BIAS[:width]))
        joint = trace(
            program, torch.tensor([_DOMAIN]), observations={name: value.unsqueeze(0)}
        ).log_joint
    assert joint is not None
    return float(joint.sum())


@pytest.mark.parametrize("case", _RECORDED["cases"])
def test_a_converted_draw_keeps_its_recorded_density(
    case: dict[str, str | float | list[float]],
) -> None:
    family, codomain = case["family"], case["codomain"]
    observed = case["observed"]
    assert isinstance(family, str) and isinstance(codomain, str)
    assert isinstance(observed, list)
    assert _RECORDED["weight"] == _WEIGHT[:1] and _RECORDED["bias"] == _BIAS[:1]
    source = _draw(family, codomain)
    compiled = _compiled(source, 1, "x", torch.tensor(observed))
    assert compiled == pytest.approx(case["compiled"], rel=1e-6)
    site = bool(observed[0]) if family == "Bernoulli" else (int(observed[0]),)
    _, joint = _run(source, {"in": _DOMAIN, **_maps(1)}, {"x": site})
    closed = (
        _bernoulli(bool(observed[0]))
        if family == "Bernoulli"
        else _poisson(int(observed[0]), 0)
    )
    assert joint == pytest.approx(closed, rel=1e-12)
    assert joint == pytest.approx(case.get("reference", closed), rel=1e-12)


@pytest.mark.parametrize(("site", "entry"), [(False, 5.0), (True, 7.0)])
def test_a_truth_value_is_read_as_its_position(site: bool, entry: float) -> None:
    """The bound name is an element of ``Fin 2`` and selects a table's entry."""
    result, joint = _run(
        _kernel("Bernoulli", "FinSet 2") + "program prog(t : Real[Fin 2]) : In -> V\n"
        "    let z <- sample kernel\n    let r = t[z]\n    return r\nexport prog\n",
        {"in": _DOMAIN, "t": (5.0, 7.0), **_maps(1)},
        {"z": site},
    )
    assert result == entry
    assert joint == pytest.approx(_bernoulli(site), rel=1e-12)


def test_a_count_is_read_as_a_real_coordinate() -> None:
    result, joint = _run(
        _kernel("Poisson", "Real 1") + "program prog : In -> V\n"
        "    let n <- sample kernel\n    let r = 0.5 * n[0]\n"
        "    return r\nexport prog\n",
        {"in": _DOMAIN, **_maps(1)},
        {"n": (3,)},
    )
    assert result == 1.5
    assert joint == pytest.approx(_poisson(3, 0), rel=1e-12)


@pytest.mark.parametrize("value", [0, 1])
def test_an_element_is_observed_at_the_value_it_reads(value: int) -> None:
    source = _observation("Bernoulli", "FinSet 2")
    _, joint = _run(source, {"in": _DOMAIN, "y": value, **_maps(1)}, {})
    closed = _bernoulli(bool(value))
    assert joint == pytest.approx(closed, rel=1e-12)
    compiled = _compiled(source, 1, "y", torch.tensor([float(value)]))
    assert compiled == pytest.approx(closed, rel=1e-6)


def test_integer_coordinates_are_observed_as_counts() -> None:
    source = _observation("Poisson", "Real 3")
    values = (1.0, 2.0, 0.0)
    _, joint = _run(source, {"in": _DOMAIN, "y": values, **_maps(3)}, {})
    closed = sum(_poisson(int(value), row) for row, value in enumerate(values))
    assert joint == pytest.approx(closed, rel=1e-12)
    compiled = _compiled(source, 3, "y", torch.tensor(values))
    assert compiled == pytest.approx(closed, rel=1e-6)


@pytest.mark.parametrize("off", [2.5, -1.5, math.inf, -math.inf, math.nan, 1e300])
def test_a_coordinate_that_is_no_integer_has_density_zero(off: float) -> None:
    source = _observation("Poisson", "Real 3")
    values = (1.0, off, 0.0)
    _, joint = _run(source, {"in": _DOMAIN, "y": values, **_maps(3)}, {})
    assert joint == -math.inf
    observed = torch.tensor(values, dtype=torch.float64)
    assert _compiled(source, 3, "y", observed) == -math.inf


def test_each_row_of_a_plate_is_scored_on_its_own() -> None:
    source = (
        _kernel("Poisson", "Real 3")
        + "program prog(z : Real[Fin Row, Fin 2]) : V -> V\n"
        "    observe y : Row <- kernel(z)\n    let r = 0.0\n"
        "    return r\nexport prog\n"
    )
    counts = ((1.0, 2.0, 0.0), (0.0, 1.0, 3.0))

    def joint(rows: tuple[tuple[float, ...], ...]) -> float:
        _, total = _run(
            source,
            {"v": (0.0,), "z": (_DOMAIN, _DOMAIN), "y": rows, **_maps(3)},
            {},
        )
        return total

    closed = sum(
        _poisson(int(value), row) for line in counts for row, value in enumerate(line)
    )
    assert joint(counts) == pytest.approx(closed, rel=1e-12)
    assert joint((counts[0], (0.0, 1.5, 3.0))) == -math.inf


def test_a_marginalized_draw_is_read_in_its_scope() -> None:
    source = (
        _kernel("Bernoulli", "FinSet 2") + "program prog(y : Real) : In -> V\n"
        "    marginalize z <- kernel\n"
        "        let m = 3.0 * real(int(z))\n"
        "        observe y <- Normal(loc=m, scale=1.0)\n"
        "    let r = 0.0\n    return r\nexport prog\n"
    )
    joint = run_program(
        lower_qvr_to_qiec(parse(source)),
        "prog",
        data={"in": _DOMAIN, "y": 2.0, **_maps(1)},
        sites={},
    ).log_joint
    closed = math.log(
        sum(
            math.exp(_bernoulli(bool(z)) - 0.5 * (2.0 - 3.0 * z) ** 2)
            / math.sqrt(2 * math.pi)
            for z in (0, 1)
        )
    )
    assert joint == pytest.approx(closed, rel=1e-12)


@pytest.mark.parametrize(
    ("family", "codomain", "site", "value"),
    [("Bernoulli", "Bool", True, 1.0), ("Poisson", "Int", 2, 2.0)],
)
def test_a_family_is_read_at_an_object_of_its_own_values(
    family: str, codomain: str, site: bool | int, value: float
) -> None:
    source = _draw(family, codomain)
    result, joint = _run(source, {"in": _DOMAIN, **_maps(1)}, {"x": site})
    closed = _bernoulli(True) if family == "Bernoulli" else _poisson(2, 0)
    assert result == site
    assert joint == pytest.approx(closed, rel=1e-12)
    compiled = _compiled(source, 1, "x", torch.tensor([value]))
    assert compiled == pytest.approx(closed, rel=1e-6)


@pytest.mark.parametrize(
    ("family", "codomain", "needed"),
    [
        ("Poisson", "Bool", "an object of Int values"),
        ("Bernoulli", "Int", "an object of Bool values"),
        ("Normal", "Int", "a coordinate space of Real coordinates"),
        (
            "Multinomial(total_count=3, probs=[0.5, 0.5])",
            "Int",
            "a space with an axis for each entry of a sample",
        ),
    ],
)
def test_a_family_of_other_values_is_refused(
    family: str, codomain: str, needed: str
) -> None:
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(_draw(family, codomain))
    assert raised.value.line == 5
    assert f"at 'Out', an object of one {codomain} value" in raised.value.message
    assert raised.value.message.endswith(f"declare the codomain as {needed}")


@pytest.mark.parametrize(
    ("family", "codomain"),
    [
        ("Bernoulli", "Bool"),
        ("Poisson", "Int"),
        ("Bernoulli", "FinSet 2"),
        ("Poisson", "Real 1"),
    ],
)
def test_latent_weights_lay_out_a_converted_kernel(family: str, codomain: str) -> None:
    loads(
        _HEAD + f"object Out : {codomain}\n"
        f"morphism kernel : In -> Out [role=kernel, weights=latent] ~ {family}\n"
        "program prog(z : Real[Fin 2]) : V -> Out\n"
        "    let x <- sample kernel(z)\n    return x\nexport prog\n"
    )


def test_a_target_names_the_draw_by_its_site() -> None:
    """The site keeps its name and the converted value takes a fresh one."""
    text = transpile(parse(_draw("Poisson", "Real 1")), target="numpyro").decode()
    assert 'x = numpyro.sample("x"' in text
    assert "x_read = x\n" in text
    assert text.rstrip().endswith("return x_read")


@pytest.mark.parametrize(
    ("family", "codomain", "scored"),
    [
        ("Poisson", "Real 1", "poisson_lpmf(y[m_Out] | y_rate)"),
        ("Bernoulli", "FinSet 2", "bernoulli_logit_lpmf(y | y_logits)"),
    ],
)
def test_a_target_scores_the_family_s_own_value(
    family: str, codomain: str, scored: str
) -> None:
    text = transpile(parse(_observation(family, codomain)), target="stan").decode()
    assert scored in text


def test_only_the_observed_family_s_density_is_read_back() -> None:
    """A density of the same shape scored under another family is kept."""
    module = lower_qvr_to_qiec(parse(_observation("Poisson", "Real 1")))
    (density,) = [
        node
        for computation in module.computations
        for node in nodes(computation.body)
        if isinstance(node, PrimitiveApplication) and node.name == "add_weight"
    ]
    read = observed_through_reading(density, {"y": "Poisson"})
    assert read is not None and isinstance(read.value, Var)
    assert read.value.local.name == "y"
    assert observed_through_reading(density, {"y": "Geometric"}) is None
    assert observed_through_reading(density, {}) is None


@pytest.mark.parametrize(
    ("counts", "expected"),
    [((2.0, 1.0), math.log(3 * 0.5**3)), ((3.0, 0.5), -math.inf)],
)
def test_a_vector_of_counts_is_in_the_image_when_each_entry_is(
    counts: tuple[float, float], expected: float
) -> None:
    source = _observation("Multinomial(total_count=3, probs=[0.5, 0.5])", "Real 2")
    _, joint = _run(source, {"in": _DOMAIN, "y": counts}, {})
    assert joint == pytest.approx(expected, rel=1e-12)
