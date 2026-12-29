"""Release comparisons must load examples the same way their owners do."""

from pathlib import Path

import pytest

from tests.cli.release_values import compare_releases as gate
from tests.cli.release_values.compare_releases import import_units, runtimes_disagree
from tests.cli.release_values.fixtures import assemble_fragments, migration_units
from tests.cli.release_values.migrate_programs import migrate_unit
from tests.cli.release_values.read_programs import Job, read_file
from tests.cli.release_values.records import FileRecord


def test_an_annotation_projection_uses_the_join_module(tmp_path: Path) -> None:
    fixtures = tmp_path / "tests/experiments/fixtures"
    fixtures.mkdir(parents=True)
    join = fixtures / "annotation-join.qvr"
    rows = fixtures / "annotation-model-rows.qvr"
    join.write_bytes(b"import std.data as D\n")
    rows.write_bytes(b"type Rows = D.List[Int]\n")
    assemble_fragments(tmp_path)
    assert join.read_bytes() == b"import std.data as D\n"
    assert rows.read_bytes() == b"import std.data as D\n\ntype Rows = D.List[Int]\n"


def test_a_module_fixture_reaches_its_import_during_migration_and_both_reads(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "tests/fixtures/modules/rsa"
    directory.mkdir(parents=True)
    helper = directory / "literal.qvr"
    helper.write_text("export define center() : Real !{} =\n    return 2.0\n")
    file = directory / "model.qvr"
    file.write_text(
        "import rsa.literal as L\n"
        "object Out : Real 1\n"
        "program draw : Unit -> Out\n"
        "    let mu <- L.center()\n"
        "    let b <- sample Normal(loc=mu, scale=1.0)\n"
        "    return b\n"
    )
    (tmp_path / "other.qvr").write_text("")
    path = str(file.relative_to(tmp_path))
    selection = [(path,)]
    units = migration_units(import_units(tmp_path), selection)
    assert units == [(str(helper.relative_to(tmp_path)), path)]
    assert migration_units(import_units(tmp_path), [("other.qvr",)]) == [("other.qvr",)]

    item = FileRecord(path=path)
    job = Job(
        root=str(tmp_path), files=(item,), repeat=False, output="", seconds=30, laws={}
    )
    before = read_file(job, item)
    assert not before.reason
    assert not migrate_unit(tmp_path, units[0], "v0.98.0", 30)
    after = read_file(job.with_(repeat=True, files=(before,)), before)
    assert not after.reason
    assert len(after.programs) == 1
    assert after.programs[0].runs
    for run in after.programs[0].runs:
        assert not run.failure
        assert run.runtime and not run.uncompiled
    assert not runtimes_disagree(after.programs[0].runs)


def test_paired_controls_require_the_expected_numerical_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = gate.working_release()
    shifted = gate.Finding(
        path="draw.qvr",
        program="shifted",
        outcome="differs",
        runtime="compiled",
        detail="the value is 3.0 and 3.5",
    )
    rescored = shifted.with_(
        program="rescored", detail="the log joint density is -1.0 and -2.0"
    )
    crossed = rescored.with_(path="equal_sizes.qvr", program="crossed")
    nested = rescored.with_(path="nested_axes.qvr", program="nested")
    observations = [shifted, rescored, crossed, nested]
    monkeypatch.setattr(gate, "compare", lambda *args, **kwargs: observations)
    assert gate.unseen_controls("v0.98.0", release, release) == []
    for missed in (
        rescored.with_(detail="replay refused"),
        rescored.with_(detail=shifted.detail),
        rescored.with_(disagrees="incorrect score"),
        rescored.with_(runtime=""),
        rescored.with_(outcome="agrees"),
    ):
        observations[1] = missed
        assert gate.unseen_controls("v0.98.0", release, release) == [missed]
    observations[1] = rescored
    observations.pop()
    with pytest.raises(ValueError, match="requires controls"):
        gate.unseen_controls("v0.98.0", release, release)
