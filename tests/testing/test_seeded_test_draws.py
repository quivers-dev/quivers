"""A test calls a drawing computation as an entry run calls it.

A computation whose row leaves a ``Random`` instance open draws, in a test,
from the test's ``seed``, exactly as ``qvr run --seed`` serves it through
the computation's draw wrapper. No program is needed, so a module that
tests its sampler this way stays importable.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.dsl import load
from quivers.qiec import ExecutionFailure, invoke_entry, run_named
from quivers.testing import run_module
from quivers.testing.runner import ModuleReport, TestResult

_LENDER = """\
export instance random : Random

export define draw() : Real !{random} =
    let u <- perform random.sample[Real](site("u"), Uniform(low=0.0, high=1.0))
    return u

export define half() : Real !{} =
    return 0.5

test "a seeded draw lies in the unit interval" [numbers=float64, seed=3] =
    expect draw() < 1.0
"""

_BORROWER = """\
import lender as L

test "an importer's own test" [numbers=float64] =
    expect L.half() == 0.5 within 1e-12

test "an importer's seeded draw" [numbers=float64, seed=3] =
    expect L.draw() < 1.0
"""


def _results(report: ModuleReport) -> dict[str, TestResult]:
    """Index a module report's results by test name.

    Parameters
    ----------
    report : ModuleReport
        The report.

    Returns
    -------
    dict[str, TestResult]
        Each test's result.
    """
    assert not report.error, report.error
    return {result.name: result for result in report.results}


def _seeded_draw(path: Path, seed: int) -> float:
    """Draw once from ``draw`` as ``qvr run --seed`` does.

    Parameters
    ----------
    path : Path
        The module's file.
    seed : int
        The run's seed.

    Returns
    -------
    float
        The drawn value.
    """
    module = load(path).qiec
    assert module is not None
    value = invoke_entry(module, "draw", seed=seed).value
    assert isinstance(value, torch.Tensor)
    return value.item()


def test_a_root_module_tests_its_sampler_with_a_seed(tmp_path: Path) -> None:
    """The module's own seeded test of a drawing define passes."""
    path = tmp_path / "lender.qvr"
    path.write_text(_LENDER)
    results = _results(run_module(path, roots=(tmp_path,)))
    assert results["a seeded draw lies in the unit interval"].status == "passed"


def test_a_module_whose_tests_draw_stays_importable(tmp_path: Path) -> None:
    """The importer loads, and its own tests and a seeded imported draw run."""
    (tmp_path / "lender.qvr").write_text(_LENDER)
    borrower = tmp_path / "borrower.qvr"
    borrower.write_text(_BORROWER)
    results = _results(run_module(borrower, roots=(tmp_path,)))
    assert results["an importer's own test"].status == "passed"
    assert results["an importer's seeded draw"].status == "passed"


@pytest.mark.parametrize("seed", [3, 11])
def test_a_test_draws_what_a_seeded_run_draws(tmp_path: Path, seed: int) -> None:
    """Under one seed a test's draw is the entry run's draw, to the bit."""
    path = tmp_path / "lender.qvr"
    path.write_text(_LENDER)
    drawn = _seeded_draw(path, seed)
    assert drawn == _seeded_draw(path, seed)
    source = _LENDER + (
        f'\ntest "the run\'s draw" [numbers=float64, seed={seed}] =\n'
        f"    expect draw() == {drawn!r} within 0.0\n"
        f'\ntest "another seed\'s draw" [numbers=float64, seed={seed + 1}] =\n'
        f"    expect draw() == {drawn!r} within 0.0\n"
    )
    path.write_text(source)
    results = _results(run_module(path, roots=(tmp_path,)))
    assert results["the run's draw"].status == "passed"
    assert results["another seed's draw"].status == "failed"


def test_a_bare_run_of_a_drawing_define_names_the_entry_forms(tmp_path: Path) -> None:
    """Run without a caller, the refusal names the forms that serve draws."""
    path = tmp_path / "lender.qvr"
    path.write_text(_LENDER)
    module = load(path).qiec
    assert module is not None
    with pytest.raises(ExecutionFailure) as refused:
        run_named(module, "draw")
    assert refused.value.diagnostic.code == "qiec-run-unhandled"
    assert refused.value.diagnostic.message.endswith(
        "Call it from a computation that handles the instance (`handle random "
        "with HANDLER in ...`), or run it as an entry (`qvr run --seed N`, "
        "`Program.run`, or a call in a test, which draws from the test's `seed`)"
    )
