"""The opt-in outcomes gate checks both meaning and the coverage of each test."""

import subprocess
from pathlib import Path

import pytest

from tests.cli.release_values import compare_releases as gate
from tests.cli.release_values.compare_releases import TOLERANCE
from tests.cli.release_values.outcomes import Job, collect, discrepancies, observe

_SOURCE = """\
define answer() : Int !{} =
    return 7
define times(x : Int) : Int !{} =
    return x + x
test "answer" =
    expect times(2) == 4
property "bits" forall (b : Bool) =
    expect b == b
property "ints" [cases=4, seed=7] forall (n : Int) =
    expect times(n) % 2 == 0
"""


def test_outcomes_check_values_names_and_the_property_plan(tmp_path: Path) -> None:
    file = tmp_path / "study.qvr"
    file.write_text(_SOURCE)
    original = {file.name: observe(file)}
    assert len(original[file.name]) == 4
    assert "define answer : Int" in original[file.name]
    assert not discrepancies(original, original, tolerance=TOLERANCE)
    for old, new, label in (
        ("return 7", "return 8", "define answer"),
        ("seed=7", "seed=8", "ints"),
        ("cases=4", "cases=6", "ints"),
        ("bits", "truth", "removed"),
        ("answer() : Int", "number() : Int", "added"),
    ):
        file.write_text(_SOURCE.replace(old, new))
        issues = discrepancies(
            original, {file.name: observe(file)}, tolerance=TOLERANCE
        )
        assert any(label in issue for issue in issues), issues


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (_SOURCE.replace("times(2) == 4", "times(2) == 5"), "failed"),
        (_SOURCE.replace("cases=4", "cases=101"), "budget"),
        ("define times(x : Int) : Int !{} =\n    return x + x\n", "found 0"),
        (
            "".join(
                f"define answer{i}() : Int !{{}} =\n    return 7\n" for i in range(33)
            ),
            "found 33",
        ),
    ],
)
def test_equal_failures_and_empty_or_excessive_runs_cannot_pass(
    tmp_path: Path, source: str, message: str
) -> None:
    file = tmp_path / "study.qvr"
    file.write_text(source)
    with pytest.raises(ValueError, match=message):
        observe(file)


def test_only_named_files_within_the_selected_tree_can_run(tmp_path: Path) -> None:
    root = tmp_path / "before"
    root.mkdir()
    target = tmp_path / "another.qvr"
    target.write_text(_SOURCE)
    output = tmp_path / "report.json"
    for files in (
        (),
        ("../another.qvr",),
        (str(target),),
        ("same.qvr",) * 2,
        tuple(f"{i}.qvr" for i in range(5)),
    ):
        with pytest.raises(ValueError):
            collect(Job(root=str(root), files=files, output=str(output)))
        assert not output.exists()


def test_outcome_gate_fails_on_a_reader_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def expired(
        name: str,
        job: Path,
        release: gate.Release,
        batches: gate.Batches,
        *,
        timeout: int,
    ) -> None:
        assert name == "outcomes"
        assert timeout == 75
        assert Job.model_validate_json(job.read_text()).files == ("study.qvr",)
        raise subprocess.TimeoutExpired(name, timeout)

    monkeypatch.setattr(gate, "run_module", expired)
    issues = gate.compare_outcomes(
        ("study.qvr",),
        tmp_path,
        tmp_path,
        previous=gate.working_release(),
        working=gate.working_release(),
        work=tmp_path,
        batches=gate.Batches(),
    )
    assert issues == ["before: outcome comparison exceeded 75 seconds"]
