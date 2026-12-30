"""A host run refuses a program output with no tensor form, by its type.

A host run returns a tensor for each output, laid out over its runs and
samples. A program may still return a product, a record or a value of a
declared type, which another program or computation receives as it is; the
module checks and loads, and a host run of it is refused with the output's
checked type and the form to write, never a crash. An element of a finite
type, such as a class drawn at a finite codomain, runs as its position.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.continuous.programs import HostDatum, MonadicProgram
from quivers.dsl import load, loads
from quivers.inference.trace import trace
from quivers.testing import run_module

HEAD = """\
object Row : FinSet 3
object Out : Real 1

family Coin : Type
    constructor Heads : Coin
    constructor Tails : Coin

object Coins : Coin

family Point : Type = {x : Real, y : Real}

define one() : Int !{} =
    return 1

test "the module runs its tests" =
    expect one() == 1 exactly

"""

REALS: dict[str, HostDatum] = {"a": torch.tensor(1.5), "b": torch.tensor(-2.0)}

CASES: dict[str, tuple[str, str, dict[str, HostDatum], str, str]] = {
    "product": (
        "program out(a : Real, b : Real) : Row -> Out * Out\n"
        "    let p = (a, b)\n"
        "    return p\n",
        "out(a, b)",
        REALS,
        "p",
        r"Product2\[Real, Real\]",
    ),
    "nested-product": (
        "object ValuesAndValues : Real 1 * Real 1\n\n"
        "program out(a : Real, b : Real) : Row -> ValuesAndValues * Real 1\n"
        "    let p = ((a, b), a)\n"
        "    return p\n",
        "out(a, b)",
        REALS,
        "p",
        r"Product2\[Product2\[Real, Real\], Real\]",
    ),
    "record": (
        "program out(a : Real, b : Real) : Row -> Point\n"
        "    let r = {x = a, y = b}\n"
        "    return r\n",
        "out(a, b)",
        REALS,
        "r",
        r"\{x : Real, y : Real\}",
    ),
    "variant": (
        "program out(a : Real, b : Real) : Row -> Coins\n"
        "    let c = Coin.Heads\n"
        "    return c\n",
        "out(a, b)",
        REALS,
        "c",
        "Coin",
    ),
    "variant-datum": (
        "program out(c : Coin) : Row -> Coins\n    return c\n",
        "out(c)",
        {"c": {"Heads": []}},
        "c",
        "Coin",
    ),
    "labelled-component": (
        "program out(a : Real, b : Real) : Row -> Point * Out\n"
        "    let r = {x = a, y = b}\n"
        "    let s = a + b\n"
        "    return (first: r, second: s)\n",
        "out(a, b)",
        REALS,
        "r",
        r"\{x : Real, y : Real\}",
    ),
}


def _source(case: str) -> str:
    body, application = CASES[case][:2]
    return HEAD + body + f"\ndefine applied = {application}\nexport applied\n"


@pytest.mark.parametrize("case", sorted(CASES))
def test_every_entry_point_accepts_the_module(case: str, tmp_path: Path) -> None:
    source = _source(case)
    path = tmp_path / "outputs.qvr"
    path.write_text(source, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert check_file(path) == []
    load(path)
    loads(source)


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_host_run_refuses_the_output_by_its_type(case: str) -> None:
    data, name, rendered = CASES[case][2:]
    morphism = loads(_source(case)).morphism
    assert isinstance(morphism, MonadicProgram)
    with pytest.raises(
        TypeError,
        match=(
            rf"^the program returns '{name}' of type {rendered}, which a host run "
            r"cannot return: a run returns a tensor for each output, laid out over "
            rf"its runs and samples, and {rendered} has no tensor form; return "
            r"tensors computed from it instead, as labelled outputs such as "
            r"`return \(first: a, second: b\)`$"
        ),
    ):
        trace(morphism, torch.zeros(1, 1), observations=data)


def test_tensor_outputs_run() -> None:
    morphism = loads(
        HEAD
        + "program out(a : Real, b : Real) : Row -> Out * Out\n"
        + "    let s = a + b\n"
        + "    let d = a - b\n"
        + "    return (first: s, second: d)\n"
        + "define applied = out(a, b)\nexport applied\n"
    ).morphism
    assert isinstance(morphism, MonadicProgram)
    output = trace(morphism, torch.zeros(1, 1), observations=REALS).output
    assert isinstance(output, dict)
    torch.testing.assert_close(output["first"].flatten(), torch.tensor([-0.5]))
    torch.testing.assert_close(output["second"].flatten(), torch.tensor([3.5]))


def test_a_drawn_class_runs_as_its_position() -> None:
    morphism = loads(
        "object In : Real 2\n"
        "object Four : FinSet 4\n"
        "morphism kernel : In -> Four ~ Categorical\n"
        "program draw : In -> Four\n"
        "    let k <- sample kernel\n"
        "    return k\n"
        "export draw\n"
    ).morphism
    assert isinstance(morphism, MonadicProgram)
    output = trace(
        morphism, torch.tensor([[0.3, -0.2]]), observations={"k": torch.tensor([2])}
    ).output
    assert isinstance(output, torch.Tensor)
    assert output.flatten().tolist() == [2]
