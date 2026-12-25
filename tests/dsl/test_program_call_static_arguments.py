"""A program call's written static arguments fix the callee's binders.

``inner[2](rates)`` instantiates ``inner``'s telescope at ``N = 2``, so a
name the call passes to a parameter that ``N`` shapes has the parameter's
type at ``2``, whether the name is a local of the caller or an input label
a scan cell reads, and whether ``inner`` is local or imported. The scan
then runs the call once per position under ``qvr check``, ``qvr test``,
``load`` and ``loads``, and an input whose extent is not the instantiated
one is refused at the scan. A program called at a static argument from
another program's body, with or without the ``program`` keyword, is
sampled at that size.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.dsl import load, loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing import run_module


def _errors(path: Path) -> list[str]:
    """The errors ``qvr check`` reports for a file.

    A program that calls a program from a cell runs on the reference
    machine, which ``qvr check`` notes; the notes are not errors.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    list[str]
        The message of each error.
    """
    return [item.message for item in check_file(path) if item.severity == "error"]


_PICK = """\
define pick[N : Nat](e : Real[Fin N], r : Real[Fin N]) : Real !{} =
    return min(e / r)
"""

_INNER = """\
program inner[N : Nat](r : Real[Fin N]) : Once -> Values
    let e : N <- sample Exponential(rate=1.0)
    let m <- pick(e, r)
    return m
"""


def _scan(callee: str, extent: int) -> str:
    """The scanning program, its cell calling ``callee`` at ``[2]``.

    Parameters
    ----------
    callee : str
        The called program's name as the cell writes it.
    extent : int
        The extent of the scan's input ``r``.

    Returns
    -------
    str
        The declarations of the cell, the scan and the scanning program.
    """
    return f"""\
program step(u_t, h_prev) : In * Val -> Val
    let m <- {callee}[2](rates)
    let h = h_prev + [m, 0.0]
    return h

define run_all = scan(step, init=h0)

program run(r : Real[Fin {extent}], start : Real[Fin 2]) : In -> Val
    let h <- apply run_all [rates = r, h0 = start]
    return h
"""


_OBJECTS = """\
object In : FinSet 1
object Val : Real 2
object Values : Real 1
object Once : FinSet 1
"""

_LOCAL = _OBJECTS + "\n" + _PICK + "\n" + _INNER + "\n" + _scan("inner", 2)

_JUMPS = (
    "object Once : FinSet 1\nobject Values : Real 1\n\n"
    + _PICK
    + "\nexport "
    + _INNER.replace("program inner", "program next_jump")
)

_IMPORTED = (
    "import jumps as J\n\nobject In : FinSet 1\nobject Val : Real 2\n\n"
    + _scan("J.next_jump", 2)
)


def _runs(value: torch.Tensor, log_joint: torch.Tensor) -> None:
    """Check one run of the scan against what the model fixes.

    The scan runs one step from ``start = [0, 0.5]`` with ``r = [1, 2]``:
    the second coordinate is carried, and the first is
    ``m = min(e_0 / 1, e_1 / 2)`` for two unit-rate exponential draws,
    whose joint log density ``-(e_0 + e_1)`` is then at most ``-3 m``.

    Parameters
    ----------
    value : torch.Tensor
        The scan's final state.
    log_joint : torch.Tensor
        The run's joint log density.
    """
    assert value.shape == (2,)
    assert float(value[1]) == 0.5
    first = float(value[0])
    assert first > 0.0
    assert float(log_joint) <= -3.0 * first


@pytest.mark.parametrize("seed", [0, 3])
def test_a_scan_cell_passes_an_input_label_at_the_written_static_size(
    tmp_path: Path, seed: int
) -> None:
    path = tmp_path / "label.qvr"
    path.write_text(_LOCAL, encoding="utf-8")
    assert _errors(path) == []
    load(path)
    data = {"r": [1.0, 2.0], "start": [0.0, 0.5], "in": [0]}
    run = loads(_LOCAL).run("run", data=data, seed=seed)
    assert isinstance(run.value, torch.Tensor)
    assert run.log_joint is not None
    _runs(run.value, run.log_joint)


def test_a_scan_cell_passes_an_input_label_to_an_imported_program(
    tmp_path: Path,
) -> None:
    (tmp_path / "jumps.qvr").write_text(_JUMPS, encoding="utf-8")
    path = tmp_path / "label.qvr"
    path.write_text(_IMPORTED, encoding="utf-8")
    assert _errors(path) == []
    program = load(path)
    data = {"r": [1.0, 2.0], "start": [0.0, 0.5], "in": [0]}
    run = program.run("run", data=data, seed=0)
    assert isinstance(run.value, torch.Tensor)
    assert run.log_joint is not None
    _runs(run.value, run.log_joint)
    imported = loads(_IMPORTED, roots=(tmp_path,))
    assert imported.run("run", data=data, seed=0).value.tolist() == (run.value.tolist())


def test_an_input_of_another_extent_is_refused_at_the_scan(tmp_path: Path) -> None:
    source = _LOCAL.replace("r : Real[Fin 2], start", "r : Real[Fin 3], start")
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(source)
    message = str(refused.value)
    assert "the scan passes 'r' with extent 3 at axis 0" in message
    assert "reads it at extent 2" in message
    path = tmp_path / "label.qvr"
    path.write_text(source, encoding="utf-8")
    diagnostics = check_file(path)
    assert any(
        "the scan passes 'r' with extent 3 at axis 0" in str(item)
        for item in diagnostics
    )


_CLOCKS = """\
object Interval : FinSet 1
object Draws : FinSet 1

object Values : Real 1

program unit_clocks[Event : Nat]() : Interval -> Values
    let clocks : Event <- sample Exponential(rate=1.0)
    return clocks

program first_of[Event : Nat](rates : Real[Fin Event]) : Interval -> Values
    let clocks <- CALL unit_clocks[Event]()
    let first = min(clocks / rates)
    return first

program clock_mean() : Draws -> Values
    let clocks <- unit_clocks[4000]()
    let average = mean(clocks)
    return average

test "unit clocks have mean one" [numbers=float64, seed=41] =
    expect clock_mean() == 1.0 within 0.064
"""


@pytest.mark.parametrize("keyword", ["", "program "], ids=["bare", "program"])
def test_a_program_called_at_a_static_argument_samples_at_that_size(
    tmp_path: Path, keyword: str
) -> None:
    source = _CLOCKS.replace("CALL ", keyword)
    path = tmp_path / "clocks.qvr"
    path.write_text(source, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert _errors(path) == []
    load(path)
    value = loads(source).run("clock_mean", seed=41).value
    assert isinstance(value, torch.Tensor)
    # 4000 unit-rate draws: the mean's standard error is 1 / sqrt(4000)
    assert abs(float(value) - 1.0) < 4.0 / 4000**0.5
