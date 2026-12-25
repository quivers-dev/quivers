"""Execute emitted Pyro files without caller-provided module globals."""

import builtins
from runpy import run_path

import pytest
import torch

from quivers.dsl import parse
from quivers.transpile import transpile

_PROGRAM_TYPES = """\
object UnitInput : FinSet 1
object Output : Real 1
"""


def _load_artifact(source, tmp_path):
    path = tmp_path / "emitted.py"
    path.write_bytes(transpile(parse(source), target="pyro"))
    return run_path(str(path))


def test_deterministic_emission_does_not_import_optional_pyro(tmp_path, monkeypatch):
    actual_import = builtins.__import__

    def import_without_pyro(name, *args, **kwargs):
        if name == "pyro" or name.startswith("pyro."):
            pytest.fail("deterministic emitted code attempted a Pyro import")
        return actual_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_pyro)
    wheel_source = "define answer() : Int !{} =\n    return 42\n"
    standalone = _load_artifact(wheel_source, tmp_path)
    assert standalone["qiec_answer"]() == 42

    deterministic = (
        _PROGRAM_TYPES
        + """
define positive(x : Real) : Real !{} =
    if x > 0.0 then
        return x
    else
        return -x

program transform(x : Real) : UnitInput -> Output
    let result <- positive(x)
    return result
export transform
"""
    )
    model = _load_artifact(deterministic, tmp_path)
    assert model["model"](-2.0) == 2.0


@pytest.mark.parametrize("via_helper", (False, True), ids=("program", "qiec-helper"))
def test_emitted_draw_imports_its_host(tmp_path, via_helper):
    pyro = pytest.importorskip("pyro")
    if via_helper:
        definitions = """
instance random : Random

define toss(p : Real) : Real !{random} =
    let bit <- perform random.sample[Bool](site("flip"), Bernoulli(probs=p))
    return real(bit)

program measure(p : Real) : UnitInput -> Output
    let result <- toss(p)
    return result
export measure
"""
    else:
        definitions = """
object Flag : Bool

program measure(p : Real) : UnitInput -> Flag
    let flip <- sample Bernoulli(probs=p)
    return flip
export measure
"""
    model = _load_artifact(_PROGRAM_TYPES + definitions, tmp_path)["model"]
    probability = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    conditioned = pyro.condition(
        model, data={"flip": torch.tensor(True if via_helper else 1.0)}
    )
    trace = pyro.poutine.trace(conditioned).get_trace(probability)
    assert trace.nodes["flip"]["is_observed"]
    value = trace.log_prob_sum()
    torch.testing.assert_close(value, probability.log())
    (gradient,) = torch.autograd.grad(value, probability)
    torch.testing.assert_close(gradient, probability.reciprocal())


def test_score_only_helper_imports_pyro_on_dispatch(tmp_path):
    pyro = pytest.importorskip("pyro")
    source = (
        _PROGRAM_TYPES
        + """
instance score : Score

define attach(x : Real) : Real !{score} =
    perform score.add(weight(x * x))
    return x

program weighted(x : Real) : UnitInput -> Output
    let result <- attach(x)
    return result
export weighted
"""
    )
    module = _load_artifact(source, tmp_path)
    assert "pyro" not in module
    point = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    trace = pyro.poutine.trace(module["model"]).get_trace(point)
    assert trace.nodes["score"]["infer"]["qiec_address"]
    value = trace.log_prob_sum()
    torch.testing.assert_close(value, point.square())
    (gradient,) = torch.autograd.grad(value, point)
    torch.testing.assert_close(gradient, 2 * point)
