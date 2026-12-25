"""Edward2 retains folded laws and constructor-specific vector shapes."""

import math
from pathlib import Path

import pytest
from scipy import stats

from quivers.dsl.parser import parse
from quivers.transpile import transpile
from tests.transpile import _docker

SOURCE = """
object Row : FinSet 3
object Values : Real 1

program half_t(scale: Real) : Row -> Values
    observe y : Row <- HalfStudentT(df=3.0, scale=scale)
    return y
export half_t
"""
SCRIPT = Path(__file__).parent / "probes" / "_scripts" / "half_student_edward2.py"


def assert_half_student_measurement(result):
    scale = 1.5
    values = [0.0, 0.5, 1.0]
    expected = stats.t.logpdf(values, df=3, scale=scale) + math.log(2)
    assert result["density"] == pytest.approx(expected.tolist(), abs=2e-6)
    gradient = sum(
        -1 / scale + 4 * value**2 / (scale * (3 * scale**2 + value**2))
        for value in values
    )
    assert result["gradient"] == pytest.approx(gradient, abs=2e-6)
    assert result["negative_is_impossible"]
    assert result["generated_nonnegative"]
    assert result["sample_nonnegative"]
    assert result["sample_mean"] == pytest.approx(
        scale * 2 * math.sqrt(3) / math.pi, abs=0.04
    )
    expected_cdf = [
        2 * stats.t.cdf(value / scale, df=3) - 1 for value in [0.25, 1.0, 3.0, 8.0]
    ]
    assert result["sample_cdf"] == pytest.approx(expected_cdf, abs=0.006)


def test_edward2_half_student_density_support_derivatives_and_sampling(scratch):
    image = "panproto-test-edward2"
    if not _docker.image_available(image):
        raise RuntimeError(f"docker image {image!r} not available")
    directory = scratch / "half-student-edward2"
    directory.mkdir(parents=True)
    (directory / "source.py").write_bytes(transpile(parse(SOURCE), target="edward2"))
    result = _docker.run_probe_script(image=image, script=SCRIPT, scratch=directory)
    assert_half_student_measurement(result)


@pytest.mark.parametrize("logits", [False, True])
@pytest.mark.parametrize("row_temperature", [False, True])
def test_edward2_relaxed_categories_preserve_scalar_and_row_temperatures(
    scratch, logits, row_temperature
):
    import torch
    from tests.transpile.test_edward2_observed import _relaxed_source

    argument = "logits=[0.2,-0.4,0.7]" if logits else "probs=[0.2,0.3,0.5]"
    source = transpile(
        parse(_relaxed_source(argument, row_temperature)), target="edward2"
    )
    values = torch.tensor([[0.2, 0.3, 0.5], [0.6, 0.1, 0.3]], dtype=torch.double)
    temperature = torch.tensor(
        [0.5, 1.2] if row_temperature else 0.7, dtype=torch.double
    )
    parameters = (
        {"logits": torch.tensor([0.2, -0.4, 0.7], dtype=torch.double)}
        if logits
        else {"probs": torch.tensor([0.2, 0.3, 0.5], dtype=torch.double)}
    )
    expected = sum(
        torch.distributions.RelaxedOneHotCategorical(tau, **parameters).log_prob(value)
        for tau, value in zip(temperature.expand(2), values, strict=True)
    )
    data = {"v": values.reshape(-1).tolist()}
    shapes = {"v": [2, 3]}
    dtypes = {"v": "float32"}
    if row_temperature:
        expected += (
            torch.distributions.LogNormal(
                torch.tensor(0.0, dtype=torch.double),
                torch.tensor(0.2, dtype=torch.double),
            )
            .log_prob(temperature)
            .sum()
        )
        data["tau"] = temperature.tolist()
        shapes["tau"] = [2]
        dtypes["tau"] = "float"
    image = "panproto-test-edward2"
    if not _docker.image_available(image):
        raise RuntimeError(f"docker image {image!r} not available")
    script = Path(__file__).parent / "probes" / "_scripts" / "edward2.py"
    result = _docker.run_probe(
        image=image,
        script=script,
        source=source,
        source_ext="py",
        points=[{"params": {}, "data": data}],
        shapes=shapes,
        dtypes=dtypes,
        scratch=scratch / "relaxed-shape",
    )
    assert result["log_densities"] == pytest.approx(
        [float(expected)], rel=2e-6, abs=2e-6
    )
