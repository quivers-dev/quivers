"""A computation's static extents in a run and in an experiment.

A run of a computation reads each static extent it is not given off the
axis that extent shapes in an argument, as a program's run reads its
extents off its data; an experiment may also fix or sweep an extent that
no argument shapes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import torch

from quivers.dsl import parse
from quivers.dsl.compiler import Compiler
from quivers.experiments import ExperimentError, plan_experiment, run_experiment
from quivers.qiec.entries import invoke_entry
from quivers.qiec.execution import ExecutionFailure

from tests.experiments._support import at, store_of

DEFINES = """define ones[n : Nat](messages : String[Fin n]) : Real[Fin n] !{} =
    return map(messages, m -> 1.0)

define tagged[n : Nat](x : Real) : Real !{} =
    return x

"""


def _module():
    module = Compiler(parse(DEFINES)).qiec_module
    assert module is not None
    return module


def test_a_run_reads_an_extent_off_the_argument_it_shapes() -> None:
    value = invoke_entry(_module(), "ones", (("a", "b", "c"),)).value
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == [1.0, 1.0, 1.0]


def test_a_given_extent_must_agree_with_the_argument() -> None:
    module = _module()
    value = invoke_entry(module, "ones", (("a", "b"),), static_arguments=("n=2",)).value
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == [1.0, 1.0]
    with pytest.raises(ExecutionFailure) as refusal:
        invoke_entry(module, "ones", (("a", "b"),), static_arguments=("n=3",))
    assert refusal.value.diagnostic.code == "qiec-run-static"
    assert "shape evidence" in refusal.value.diagnostic.message


def test_an_extent_no_argument_shapes_must_be_given() -> None:
    module = _module()
    with pytest.raises(ExecutionFailure) as refusal:
        invoke_entry(module, "tagged", (1.5,))
    assert refusal.value.diagnostic.code == "qiec-run-static"
    assert "'n'" in refusal.value.diagnostic.message
    assert (
        invoke_entry(module, "tagged", (1.5,), static_arguments=("n=4",)).value == 1.5
    )


def _experiment(root: Path, clauses: str, entry: str = "ones") -> Path:
    source = root / "model.qvr"
    source.write_text(
        DEFINES
        + f"experiment counted\n    program {entry}\n{clauses}"
        + "    infer sample\n    seed 0\n",
        encoding="utf-8",
    )
    return source


def test_an_experiment_runs_a_computation_whose_extent_its_data_fixes(
    tmp_path: Path,
) -> None:
    source = _experiment(tmp_path, '    fix messages = ["a", "b", "c"]\n')
    (run,) = run_experiment(plan_experiment(source), store=store_of(tmp_path))
    assert at(run.record, "outputs", "result", "value") == [1.0, 1.0, 1.0]


def test_an_experiment_fixes_and_sweeps_an_extent(tmp_path: Path) -> None:
    source = _experiment(
        tmp_path, '    fix n = 3\n    fix messages = ["a", "b", "c"]\n'
    )
    (run,) = run_experiment(plan_experiment(source), store=store_of(tmp_path))
    assert at(run.record, "outputs", "result", "value") == [1.0, 1.0, 1.0]
    swept = _experiment(tmp_path, "    sweep n in [1, 2]\n    fix x = 1.5\n", "tagged")
    runs = run_experiment(plan_experiment(swept), store=store_of(tmp_path))
    assert [at(item.record, "outputs", "result", "value") for item in runs] == [
        1.5,
        1.5,
    ]


def test_an_experiment_gives_an_extent_only_a_natural_number(tmp_path: Path) -> None:
    source = _experiment(tmp_path, "    fix n = 2.5\n    fix x = 1.5\n", "tagged")
    with pytest.raises(ExperimentError) as refusal:
        plan_experiment(source)
    assert refusal.value.code == "experiment-name"
    assert "natural number" in str(refusal.value)
