"""A program let reads an annotated value ``(v : T)`` as ``v`` at type ``T``.

An annotation is a checked ascription: the checker lowers ``v`` with ``T``
expected, so an integer literal annotated ``Real`` is a real number. The
compiled runtime evaluates the annotated value as that value, wherever the
annotation stands: as a let's whole value, inside an arithmetic expression,
as a tensor literal, and as a constructor's field. Each module loads
through every entry point, and a host run returns what the checked machine
does.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import load, loads
from quivers.inference.trace import trace
from quivers.testing import run_module

_HEAD = """\
object Row : FinSet 1
object Out : Real 1

family Holder : Type
    constructor Full : Real -> Holder

"""

#: Each body binds ``c`` from an annotated value; ``out(a)`` returns
#: ``c + a``, so at ``a = 0.5`` it returns the value beside the body.
_BODIES = {
    "whole": ("    let c = (2.0 : Real)\n", 2.5),
    "integer-literal": ("    let c = (2 : Real)\n", 2.5),
    "nested": ("    let c = (2.0 : Real) * 1.5 + 1.0\n", 4.5),
    "tensor": ("    let v = ([1, 3] : Real[Fin 2])\n    let c = v[1] / 2.0\n", 2.0),
    "constructor-field": (
        "    let h = Holder.Full((2.0 : Real) + a)\n    let c = 2.0\n",
        2.5,
    ),
}


def _source(body: str, expected: float) -> str:
    return (
        _HEAD
        + "program out(a : Real) : Row -> Out\n"
        + body
        + "    let s = c + a\n    return s\n\n"
        + "define drawn(a : Real) : Real !{} =\n"
        + "    let x <- out(a)\n    return x\n\n"
        + 'test "the checked machine runs the program" =\n'
        + f"    expect drawn(0.5) == {expected} within 1e-12\n\n"
        + "define applied = out(a)\nexport applied\n"
    )


def _host(source: str) -> torch.Tensor:
    morphism = loads(source).morphism
    assert isinstance(morphism, MonadicProgram)
    output = trace(
        morphism, torch.zeros(1, 1), observations={"a": torch.tensor(0.5)}
    ).output
    assert isinstance(output, torch.Tensor)
    return output


@pytest.mark.parametrize("form", sorted(_BODIES))
def test_every_entry_point_accepts_the_annotation(form: str, tmp_path: Path) -> None:
    source = _source(*_BODIES[form])
    path = tmp_path / "annotated.qvr"
    path.write_text(source, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert [d for d in check_file(path) if d.severity == "error"] == []
    load(path)
    loads(source)


@pytest.mark.parametrize("form", sorted(_BODIES))
def test_a_host_run_returns_the_checked_value(form: str) -> None:
    source, expected = _BODIES[form]
    torch.testing.assert_close(
        _host(_source(source, expected)).flatten().double(),
        torch.tensor([expected], dtype=torch.float64),
    )


def test_an_integer_literal_annotated_real_is_a_real_number() -> None:
    source = (
        _HEAD
        + "program out(a : Real) : Row -> Out\n"
        + "    let c = (2 : Real)\n    return c\n\n"
        + "define applied = out(a)\nexport applied\n"
    )
    output = _host(source)
    assert output.is_floating_point(), output.dtype
    torch.testing.assert_close(output.flatten().double(), torch.tensor([2.0]).double())


def test_an_annotated_location_is_drawn_from_and_scored() -> None:
    source = """\
object Row : FinSet 1
object Out : Real 1
program p : Row -> Out
    let c = (2.0 : Real)
    let y <- sample Normal(loc=c, scale=1.0)
    return y
export p
"""
    module = loads(source)
    run = module.run("p", sites={"y": torch.tensor(0.5)})
    torch.testing.assert_close(
        torch.as_tensor(run.value).double(), torch.tensor(0.5).double()
    )
    morphism = module.morphism
    assert isinstance(morphism, MonadicProgram)
    recorded = trace(morphism, torch.zeros(1, 1), observations={"y": torch.tensor(0.5)})
    assert recorded.log_joint is not None
    expected = torch.distributions.Normal(2.0, 1.0).log_prob(torch.tensor(0.5))
    torch.testing.assert_close(recorded.log_joint.sum().double(), expected.double())
    scored = morphism.log_joint(torch.zeros(1, 1), {"y": torch.tensor([0.5])})
    torch.testing.assert_close(scored.sum().double(), expected.double())
