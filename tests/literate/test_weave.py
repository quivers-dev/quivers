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
    ("old", "new", "changed"),
    [
        ("fix n = 4", "fix n = 5", "settings"),
        ("seed 1", "seed 2", "settings"),
        ("return n * 3", "return n * 3 + 0", "program"),
    ],
    ids=["fixed-value", "seed", "program"],
)
def test_a_stale_woven_result_is_refused_with_its_location(
    tmp_path: Path, old: str, new: str, changed: str
) -> None:
    path = _woven(tmp_path)
    path.write_text(path.read_text().replace(old, new))
    (problem,) = check_document(path)
    assert problem.code == "woven-stale"
    assert (problem.experiment, problem.changed) == ("tripled", (changed,))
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


@pytest.mark.parametrize("link", ["", "link Worlds = example"])
def test_prose_references_resolve_before_and_after_linking(
    tmp_path: Path, link: str
) -> None:
    (tmp_path / "contract.qvr").write_text(
        "export signature Model\n"
        "    define weight() : Real !{}\n\n"
        "hole Worlds : Model\n"
    )
    (tmp_path / "example.qvr").write_text(
        "export define weight() : Real !{} =\n    return 1.0\n"
    )
    (tmp_path / "scores.qvr").write_text(
        "import contract\nimport Worlds\n\n"
        "define hidden() : Real !{} =\n    Worlds.weight()\n\n"
        "export define score() : Real !{} =\n    hidden()\n"
    )
    path = _document(
        tmp_path,
        "Use {qvr:ref}`report`, {qvr:ref}`S.score`, and {qvr:ref}`W.weight`.\n"
        "Compare terms with {qvr:ref}`Term.eq`.\n"
        "Misspelled {qvr:ref}`reprot`.\n"
        "Private {qvr:ref}`S.hidden`.\n"
        "Unknown member {qvr:ref}`Term.equal`.\n\n"
        "```qvr\n"
        "import contract\nimport Worlds as W\nimport scores as S\n"
        f"{link}\n\n"
        "family Term : Type deriving (Eq)\n"
        "    constructor Leaf : Term\n\n"
        "export define report() : Real !{} =\n    S.score()\n```\n",
    )
    problems = check_document(path)
    assert [(item.code, item.line) for item in problems] == [
        ("prose-reference", 3),
        ("prose-reference", 4),
        ("prose-reference", 5),
    ]
    assert "private" in problems[1].message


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


FITS = """object Obs : FinSet 1
object Row : FinSet _

export program by_row(ys : Real[Fin Row]) : Row -> Real 1
    let mu <- sample Normal(loc=0.0, scale=10.0)
    observe ys : Row <- Normal(loc=mu, scale=0.5)
    return mu
"""

CHAPTER = """# Chapter

```qvr
import fits as F

export define levels(k : Int) : Real[Fin 3] !{} =
    let v = k * 1.0
    return [v, v + 1.0, v + 2.0]

experiment leveled
    program levels
    fix k = 2
    infer sample
    seed 1

experiment fit_file
    program F.by_row
    data ys <- "rows.json"
    infer svi(steps = 20, draws = 20)
    seed 5

experiment tripled
    program triple
    fix n = 4
    infer sample
    seed 1

define triple(n : Int) : Int !{} =
    return n * 3
```

```{experiment} leveled
```

```{experiment} fit_file
```

```{experiment} tripled
```
"""

ADDED = """
```qvr
experiment fit_file_again
    program F.by_row
    data ys <- "rows.json"
    infer svi(steps = 20, draws = 40)
    seed 6
```
"""


def _chapter(root: Path) -> Path:
    (root / ".qvr").mkdir(exist_ok=True)
    (root / "fits.qvr").write_text(FITS)
    (root / "rows.json").write_text("[0.5, 1.0, 1.5]\n")
    path = root / "chapter.qvr.md"
    path.write_text(CHAPTER)
    path.write_text(weave_document(path, store=store_of(root)).text)
    return path


def test_every_stale_result_is_reported_with_what_changed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two independently stale results are both reported, a current one is not.

    Adding an experiment that reads the same JSON file leaves the woven fit
    of that file current; editing the draw's program and the file then makes
    exactly those two results stale, each named with the input that changed.

    Parameters
    ----------
    tmp_path : Path
        The project directory.
    capsys : pytest.CaptureFixture[str]
        The command's captured output.
    """
    path = _chapter(tmp_path)
    assert check_document(path) == ()
    path.write_text(path.read_text() + ADDED)
    assert check_document(path) == ()
    path.write_text(path.read_text().replace("v + 2.0]", "v + 3.0]"))
    (tmp_path / "rows.json").write_text("[0.5, 1.0, 2.5]\n")
    problems = check_document(path)
    assert [(item.code, item.experiment, item.changed) for item in problems] == [
        ("woven-stale", "leveled", ("program",)),
        ("woven-stale", "fit_file", ("data ys",)),
    ]
    assert "its program levels hashes" in problems[0].message
    assert "data ys pins" in problems[1].message
    assert weave_cli.main(_args(path, check=True)) == 1
    err = capsys.readouterr().err
    assert err.count("error[woven-stale]") == 2
    assert "experiment leveled" in err and "experiment fit_file" in err
    assert "tripled" not in err


def test_a_result_reading_a_stale_experiment_names_it(tmp_path: Path) -> None:
    """A fit of a draw whose result is stale names the draw as what changed.

    Parameters
    ----------
    tmp_path : Path
        The project directory.
    """
    (tmp_path / ".qvr").mkdir(exist_ok=True)
    (tmp_path / "fits.qvr").write_text(FITS)
    (tmp_path / "rows.json").write_text("[0.5, 1.0, 1.5]\n")
    path = tmp_path / "chapter.qvr.md"
    path.write_text(
        CHAPTER.replace('data ys <- "rows.json"', "data ys <- experiment leveled")
    )
    path.write_text(weave_document(path, store=store_of(tmp_path)).text)
    path.write_text(path.read_text().replace("fix k = 2", "fix k = 3"))
    problems = check_document(path)
    assert [(item.experiment, item.changed) for item in problems] == [
        ("leveled", ("settings",)),
        ("fit_file", ("upstream leveled",)),
    ]


def test_a_weave_computes_only_the_stale_results(tmp_path: Path) -> None:
    """A current woven result is kept without its records being read.

    With an empty store, a weave after the draw's program changed computes
    the draw alone: the woven fit and the tripling are current, so they are
    neither recomputed nor rewritten.

    Parameters
    ----------
    tmp_path : Path
        The project directory.
    """
    path = _chapter(tmp_path)
    path.write_text(path.read_text().replace("v + 2.0]", "v + 3.0]"))
    empty = tmp_path / "elsewhere"
    (empty / ".qvr").mkdir(parents=True)
    result = weave_document(path, store=store_of(empty))
    assert (result.woven, result.computed) == (("leveled",), 1)
    path.write_text(result.text)
    assert check_document(path) == ()
    rerun = weave_document(path, store=store_of(empty), rerun=True)
    assert rerun.woven == ("leveled", "fit_file", "tripled")
