"""A module's programs draw through its own instances, imported or not.

A module declaring ``instance random : Random`` makes that instance its
programs' own. Its programs address it whether the module is checked alone
or imported, so a module that checks alone also loads in every importer.
A module declaring none shares the built-in instance.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.dsl import load
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import invoke_entry

_DECLARED = """\
export instance random : Random

object Once : FinSet 1

export define draw() : Real !{random} =
    let u <- perform random.sample[Real](site("u"), Uniform(low=0.0, high=1.0))
    return u

export define half() : Real !{} =
    return 0.5

object Values : Real 1

export program own() : Once -> Values
    let u <- draw()
    return u
"""

_IMPORTER = """\
import lender as L

define half() : Real !{} =
    let h <- L.half()
    return h
"""


def _draw(module_path: Path, entry: str, roots: tuple[Path, ...], seed: int) -> float:
    """Run one program entry under a seed and return its value.

    Parameters
    ----------
    module_path : Path
        The module's file.
    entry : str
        The entry's name.
    roots : tuple[Path, ...]
        The module search roots.
    seed : int
        The run's seed.

    Returns
    -------
    float
        The program's returned value.
    """
    module = load(module_path, roots=roots).qiec
    assert module is not None
    value = invoke_entry(module, entry, seed=seed).value
    assert isinstance(value, torch.Tensor)
    return value.item()


@pytest.mark.parametrize("declared", [True, False])
def test_a_module_whose_program_draws_loads_in_its_importer(
    tmp_path: Path, declared: bool
) -> None:
    """Declared or shared, the program's instance survives the import."""
    source = (
        _DECLARED
        if declared
        else _DECLARED.replace("export instance random : Random\n\n", "")
    )
    (tmp_path / "lender.qvr").write_text(source)
    importer = tmp_path / "borrower.qvr"
    importer.write_text(_IMPORTER)
    module = load(importer, roots=(tmp_path,)).qiec
    assert module is not None
    assert invoke_entry(module, "half").value == pytest.approx(0.5, abs=0.0)


def test_an_imported_program_draws_what_it_draws_alone(tmp_path: Path) -> None:
    """Under one seed the imported program's draw is its draw alone."""
    lender = tmp_path / "lender.qvr"
    lender.write_text(_DECLARED)
    importer = tmp_path / "borrower.qvr"
    importer.write_text(_IMPORTER)
    alone = _draw(lender, "own", (tmp_path,), 5)
    assert 0.0 <= alone < 1.0
    assert _draw(importer, "lender:own", (tmp_path,), 5) == alone


def test_a_root_program_cannot_carry_an_imported_modules_instance(
    tmp_path: Path,
) -> None:
    """Another module's instance is its own, outside the program's row."""
    (tmp_path / "lender.qvr").write_text(_DECLARED)
    importer = tmp_path / "borrower.qvr"
    importer.write_text(
        _IMPORTER
        + """
object Twice : FinSet 1

program mine() : Twice -> Twice
    let u <- L.draw()
    return u
"""
    )
    with pytest.raises(QiecDiagnosticError, match="lender:random : Random") as refused:
        load(importer, roots=(tmp_path,))
    assert refused.value.code == "qiec-program"
