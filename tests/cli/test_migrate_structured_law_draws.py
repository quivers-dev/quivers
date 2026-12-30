"""A draw from a law of terms keeps its spelling, and the target judges it."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch

from quivers.cli import migrate as migrate_cli
from quivers.cli.migrations import v0_98_0_to_v0_99_0 as hop
from quivers.cli.migrations._features import Feature
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

(FEATURE,) = (item for item in hop.FEATURES if item.name == "structured_law_draws")
PROBES = {probe.name: probe.source for probe in FEATURE.probes}


def _run(path: Path) -> int:
    """Migrate one v0.98.0 file from the command line.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    int
        The exit code.
    """
    return migrate_cli.main(
        argparse.Namespace(
            check=False,
            roots=None,
            from_ref="v0.98.0",
            to_ref=["HEAD"],
            output=None,
            dry_run=False,
            paths=[str(path)],
        )
    )


@pytest.mark.parametrize("name", PROBES)
def test_the_hop_rewrites_nothing(name: str) -> None:
    assert isinstance(FEATURE, Feature)
    assert hop.migrate(PROBES[name]) == PROBES[name]


def test_a_bound_law_is_accepted_and_drawn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "bound.qvr"
    path.write_bytes(PROBES["bound"])
    assert _run(path) == 0
    assert "refuses" not in capsys.readouterr().err
    assert path.read_bytes() == PROBES["bound"]
    code = {"code": torch.tensor([0.7, -0.2], dtype=torch.float64)}
    compiled = loads(path.read_text())
    decoders = compiled.decoders
    assert isinstance(decoders, dict)
    decoders["D"].double()
    run = compiled.run("drawn", data=code, seed=0)
    assert str(run.value) in {"Red", "Blue"}


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("over-a-plate", "a draw over Block needs a law of numbers"),
        ("mixture", "Mixture is built from laws of numbers"),
    ],
)
def test_a_draw_that_never_ran_is_reported_at_its_step(
    name: str, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "refused.qvr"
    path.write_bytes(PROBES[name])
    with pytest.raises(QiecDiagnosticError, match=message) as refusal:
        loads(PROBES[name].decode())
    line = PROBES[name].decode().splitlines().index("    let law <- D.law(code)") + 2
    assert refusal.value.line == line
    assert _run(path) == 1
    report = capsys.readouterr().err
    place = f"{path}:{line}:{refusal.value.column + 1}: error: "
    assert f"{place}the target refuses the migrated file: " in report
    assert message in report
    assert path.read_bytes() == PROBES[name]
