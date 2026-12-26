"""A released test of an application migrates unchanged and still runs once."""

from __future__ import annotations

from pathlib import Path

from quivers.cli.migrations import compose_migration
from quivers.cli.migrations.v0_97_0_to_v0_98_0.functor_tests import FEATURE
from quivers.testing import run_module


def test_a_top_level_test_of_an_application_keeps_its_source_and_result(
    tmp_path: Path,
) -> None:
    (probe,) = FEATURE.probes
    migrated = compose_migration("v0.97.0", "HEAD")(probe.source)
    assert migrated == probe.source
    path = tmp_path / "main.qvr"
    path.write_bytes(migrated)
    report = run_module(path, roots=(tmp_path,))
    assert report.error == ""
    assert [(result.name, result.status) for result in report.results] == [
        ("a doubled rate", "passed"),
        ("a rate is its own", "passed"),
    ]
