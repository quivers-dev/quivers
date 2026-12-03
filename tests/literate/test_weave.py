"""Woven experiment results carry their hashes and are refused when stale."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from quivers.cli import weave as weave_cli
from quivers.dsl.literate import experiment_directives
from quivers.experiments import plan_experiment
from quivers.literate import check_document, weave_document

from tests.experiments._support import store_of

DOCUMENT = """# Tripling

We triple a number with {qvr:ref}`triple`.

```qvr
define triple(n : Int) : Int !{} =
    return n * 3

experiment tripled
    program triple
    fix n = 4
    infer sample
    seed 1
    sweep m in [1, 2]
```

The result:

```{experiment} tripled
```

More prose.
"""


def _document(root: Path, text: str = DOCUMENT) -> Path:
    (root / ".qvr").mkdir(parents=True, exist_ok=True)
    path = root / "tripling.qvr.md"
    path.write_text(text)
    return path


def _woven(root: Path) -> Path:
    path = _document(root, DOCUMENT.replace("    sweep m in [1, 2]\n", ""))
    result = weave_document(path, store=store_of(root))
    path.write_text(result.text)
    return path


def test_weaving_writes_the_result_with_its_hashes(tmp_path: Path) -> None:
    path = _woven(tmp_path)
    plan = plan_experiment(path, "tripled")
    (directive,) = experiment_directives(path.read_text())
    assert directive.recorded_hash == plan.hash
    assert directive.body == (
        f":hash: {plan.hash}\n:program: {plan.entry_hash}\nvalue = 12\n"
    )
    assert path.read_text().endswith("```\n\nMore prose.\n")
    assert check_document(path) == ()


def test_weaving_again_reads_the_stored_record(tmp_path: Path) -> None:
    path = _woven(tmp_path)
    again = weave_document(path, store=store_of(tmp_path))
    assert again.computed == 0
    assert again.text == path.read_text()


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("fix n = 4", "fix n = 5"),
        ("seed 1", "seed 2"),
        ("return n * 3", "return n * 3 + 0"),
    ],
    ids=["fixed-value", "seed", "program"],
)
def test_a_stale_woven_result_is_refused_with_its_location(
    tmp_path: Path, old: str, new: str
) -> None:
    path = _woven(tmp_path)
    path.write_text(path.read_text().replace(old, new))
    (problem,) = check_document(path)
    assert problem.code == "woven-stale"
    assert (problem.line, problem.column) == (18, 16)
    assert "run qvr weave" in problem.message


def test_prose_edits_leave_a_woven_result_current(tmp_path: Path) -> None:
    path = _woven(tmp_path)
    path.write_text(
        path.read_text().replace("More prose.", "Much more prose,\nover two lines.")
    )
    assert check_document(path) == ()


def test_an_unwoven_directive_and_an_unknown_experiment_are_refused(
    tmp_path: Path,
) -> None:
    path = _document(
        tmp_path,
        DOCUMENT.replace("    sweep m in [1, 2]\n", "")
        + "\n```{experiment} nothing\n```\n",
    )
    problems = check_document(path)
    assert [(item.code, item.line) for item in problems] == [
        ("woven-missing", 18),
        ("woven-experiment", 23),
    ]


def test_a_broken_prose_reference_fails_the_check(tmp_path: Path) -> None:
    path = _woven(tmp_path)
    path.write_text(
        path.read_text().replace("{qvr:ref}`triple`", "{qvr:ref}`quadruple`")
    )
    (problem,) = check_document(path)
    assert (problem.code, problem.line, problem.column) == ("prose-reference", 3, 34)
    assert problem.render().startswith(f"{path}:3:34: error[prose-reference]")


def test_a_swept_experiment_weaves_one_line_per_point(tmp_path: Path) -> None:
    path = _document(tmp_path)
    text = (
        path.read_text()
        .replace("    sweep m in [1, 2]\n", "    sweep n in [1, 2]\n")
        .replace("    fix n = 4\n", "")
    )
    path.write_text(text)
    path.write_text(weave_document(path, store=store_of(tmp_path)).text)
    (directive,) = experiment_directives(path.read_text())
    assert directive.body.splitlines()[2:] == ["[n=1] value = 3", "[n=2] value = 6"]


def _args(*documents: Path, check: bool) -> argparse.Namespace:
    return argparse.Namespace(
        documents=[str(item) for item in documents], check=check, rerun=False, root=None
    )


def test_the_command_weaves_and_its_check_exits_nonzero_when_stale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _document(tmp_path, DOCUMENT.replace("    sweep m in [1, 2]\n", ""))
    assert weave_cli.main(_args(path, check=True)) == 1
    assert "woven-missing" in capsys.readouterr().err
    assert weave_cli.main(_args(path, check=False)) == 0
    assert weave_cli.main(_args(path, check=True)) == 0
    path.write_text(path.read_text().replace("fix n = 4", "fix n = 6"))
    assert weave_cli.main(_args(path, check=True)) == 1
    assert "woven-stale" in capsys.readouterr().err
