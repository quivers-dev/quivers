"""The comparison of a program's values at two releases.

Both sides run under the working release here, on sources that differ by hand,
so each kind of difference is seen to be reported. The comparison with an
earlier release's environment is the command
`tests.cli.release_values.compare_releases`.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.types import TypeVariable
from tests.cli.release_values.compare_releases import (
    Batches,
    Finding,
    Release,
    compare,
    compare_migrated,
    compare_program,
    copy_sources,
    extract_revision,
    extract_test_programs,
    failed,
    import_units,
    main,
    migrate,
    previous_release,
    reading_times,
    report,
    shard,
    source_files,
    unseen_controls,
    working_release,
)
from tests.cli.release_values.migrate_programs import migrate_unit
from tests.cli.release_values.program_inputs import (
    STYLES,
    InputError,
    InputStyle,
    program_inputs,
    type_input,
)
from tests.cli.release_values import read_programs
from tests.cli.release_values.read_programs import ProgramReader
from tests.cli.release_values.records import (
    ProgramRecord,
    RunRecord,
    decode,
    difference,
    encode,
)

PREVIOUS, WORKING = previous_release(sys.executable), working_release()

_COUNTS = """object Out : Real 1
object Count : Int
object Start : FinSet 1

program drawn(level : Real) : Start -> {codomain}
    let rate = level + 2.0
    let x <- sample Poisson(rate=rate)
    let y = {value}
    return y
"""


def _entry(source: str) -> ProgramEntry:
    module = loads(source).qiec
    assert module is not None
    return module.entries[0]


_HALVED = _COUNTS.format(value="1.0 * (x / 2)", codomain="Out")
_APPLIED = """object Out : Real 1
object Start : FinSet 1

program applied(f : Real -> Real) : Start -> Out
    let y = f(1.0)
    return y
"""

_CASES: dict[str, tuple[str, str, str, str]] = {
    "same": (_HALVED, _HALVED, "agrees", "6 runs"),
    "value": (_HALVED, _HALVED.replace("x / 2)", "x) / 2.0"), "differs", "value is "),
    "kind": (
        _HALVED,
        _COUNTS.format(value="x / 2", codomain="Count"),
        "differs",
        "of kind float, ",
    ),
    "density": (
        _HALVED,
        _HALVED.replace("level + 2.0", "level + 2.5"),
        "differs",
        "log joint density",
    ),
    "family": (
        _HALVED,
        _HALVED.replace("Poisson", "Exponential"),
        "differs",
        "is from Exponential and was from Poisson",
    ),
    "more_draws": (
        _HALVED,
        _HALVED.replace(
            "    let y", "    let z <- sample Normal(loc=0.0, scale=1.0)\n    let y"
        ),
        "differs",
        "more than the 1 recorded values",
    ),
    "name": (
        _HALVED,
        _HALVED.replace("drawn(", "renamed("),
        "differs",
        "no program has its name",
    ),
    "parameter": (
        _HALVED,
        _HALVED.replace("level", "height"),
        "differs",
        "missing parameter(s) height",
    ),
    "refused": (
        _HALVED,
        _HALVED.replace("return y", "return z"),
        "differs",
        "the working release refuses the migrated file",
    ),
    "template": (_APPLIED, _APPLIED, "not compared", "no entry point"),
    "broken": ("object A :: 2\n", _HALVED, "not compared", "the previous release"),
    "unmigrated": (_HALVED, "", "not compared", "the file has no migrated counterpart"),
}
"""A source at each side, and the outcome and detail expected; an empty source
is a file the migration left out."""


@pytest.fixture(scope="module")
def findings(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Finding]:
    """The finding of each case, from one comparison of all of them."""
    root = tmp_path_factory.mktemp("releases")
    for place, side in enumerate(("before", "after")):
        (root / side).mkdir()
        for name, case in _CASES.items():
            if case[place]:
                (root / side / f"{name}.qvr").write_text(case[place])
    found = compare(
        root / "before",
        root / "after",
        previous=PREVIOUS,
        working=WORKING,
        work=root,
        batches=Batches(size=5),
    )
    assert len(found) == len(_CASES)
    return {finding.path.removesuffix(".qvr"): finding for finding in found}


@pytest.mark.parametrize("name", _CASES)
def test_each_difference_is_reported(findings: dict[str, Finding], name: str) -> None:
    _, _, outcome, detail = _CASES[name]
    assert findings[name].outcome == outcome, findings[name].detail
    assert detail in findings[name].detail


def test_a_program_without_a_comparison_is_listed(findings: dict[str, Finding]) -> None:
    text = report(list(findings.values()))
    assert "not compared: template.qvr applied: " in text
    assert text.endswith("agrees: 1, differs: 8, not compared: 3")


def test_a_control_that_does_not_differ_is_unseen() -> None:
    """The controls are of another release, so this one reads them alike."""
    unseen = unseen_controls("v0.97.0", PREVIOUS, WORKING)
    assert {finding.outcome for finding in unseen} == {"agrees"}
    with pytest.raises(FileNotFoundError, match="no control program for v0.1.0"):
        unseen_controls("v0.1.0", PREVIOUS, WORKING)


def test_a_migration_goes_on_from_its_last_unit(tmp_path: Path) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    before.mkdir()
    good = "object A : FinSet 2\n"
    for name, text in (("bad", "object A :: 2\n"), ("good", good), ("late", good)):
        (before / f"{name}.qvr").write_text(text)

    def migrated() -> list[str]:
        refused = migrate(
            before,
            after,
            "v0.97.0",
            working=WORKING,
            work=tmp_path,
            batches=Batches(),
            units=import_units(before),
        )
        assert not any(record.unfinished for record in refused.values())
        return list(refused)

    assert migrated() == ["bad.qvr"]
    assert source_files(after) == ("good.qvr", "late.qvr")
    log = tmp_path / "migrated.jsonl"
    records = log.read_text().splitlines()
    assert len(records) == 3
    log.write_text("".join(f"{line}\n" for line in records[:2]))
    (after / "good.qvr").write_text("kept\n")
    (after / "late.qvr").unlink()
    assert migrated() == ["bad.qvr"]
    assert log.read_text().splitlines() == records
    assert (after / "good.qvr").read_text() == "kept\n"
    assert (after / "late.qvr").read_text() == good
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "after",
        "before",
        "migrated.jsonl",
    ]


_LITERATE = f"""# A drawn count

A module page, whose prose is no source.

```qvr
{_HALVED}```

The program above halves what it draws.
"""


def test_a_literate_module_is_migrated_and_compared(tmp_path: Path) -> None:
    """Its blocks are read as the release's own loader reads them."""
    before = tmp_path / "before"
    before.mkdir()
    (before / "page.qvr.md").write_text(_LITERATE)
    found = compare_migrated(
        before, "v0.97.0", previous=PREVIOUS, working=WORKING, work=tmp_path
    )
    assert [(item.program, item.outcome) for item in found] == [("drawn", "agrees")]
    assert "before: 1 files in " in reading_times(tmp_path)


def test_a_release_that_does_not_import_is_unfinished(tmp_path: Path) -> None:
    """A migration that cannot start refuses nothing, and nothing passes."""
    before, broken = tmp_path / "before", tmp_path / "broken"
    before.mkdir()
    (before / "good.qvr").write_text(_HALVED)
    (broken / "quivers").mkdir(parents=True)
    (broken / "quivers" / "__init__.py").write_text("raise ImportError('halfway')\n")
    working = Release(python=WORKING.python, path=(str(broken), *WORKING.path))
    (found,) = compare_migrated(
        before, "v0.97.0", previous=PREVIOUS, working=working, work=tmp_path
    )
    assert found.outcome == "unfinished" and "halfway" in found.detail
    assert failed([found]) == [found]


@pytest.mark.parametrize("side", ["previous", "working"])
def test_a_program_that_exceeds_its_time_is_unfinished(side: str) -> None:
    done = ProgramRecord(name="p", runs=(RunRecord(style="a", seed=0),))
    late = ProgramRecord(name="p", reason="it exceeded 900 seconds", unfinished=True)
    before, after = (late, done) if side == "previous" else (done, late)
    outcome, detail = compare_program(before, after)
    assert outcome == "unfinished"
    assert detail == f"at the {side} release, it exceeded 900 seconds"
    finding = Finding(path="a.qvr", program="p", outcome=outcome, detail=detail)
    assert failed([finding]) == [finding]


def test_time_that_ends_is_no_refusal_of_the_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The interrupted code cannot take the end of its time for an error."""

    def endless(*given: str, **named: str) -> None:
        for _ in range(2):
            try:
                time.sleep(2)
            except Exception:  # noqa: BLE001, S112 - a program's own handler
                continue
        raise ValueError("the program ends")

    monkeypatch.setattr(read_programs, "invoke_entry", endless)
    module = loads(_HALVED).qiec
    assert module is not None
    record = ProgramReader(module).fresh(module.entries[0], 1)
    assert record.unfinished and record.reason == "it exceeded 1 seconds"
    assert not record.runs


def test_another_release_than_the_named_one_is_refused(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    with pytest.raises(SystemExit):
        main(["--previous", sys.executable, "--from", "v0.1.0", str(tmp_path)])
    assert "and not v0.1.0" in capsys.readouterr().err


def test_a_package_is_copied_with_its_build(tmp_path: Path) -> None:
    """The build's modules but not its cache are carried, and are no sources."""
    kept = ("src/a.qvr", "src/b.qvr.md", "qvr.toml", ".qvr/dep/c.qvr", ".qvr/lock")
    for name in (*kept, ".git/d.qvr", ".qvr/cache/e.qvr", "notes.txt"):
        path = tmp_path / "package" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    target = tmp_path / "copy"
    copy_sources(tmp_path / "package", target)
    copied = {str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()}
    assert copied == set(kept)
    assert source_files(target) == ("src/a.qvr", "src/b.qvr.md")


_TEST_FILE = '''ONE = """
    object A : FinSet 2
    program p : A -> A
"""
SAID = "a program is no source"

TWO = """export program q : B -> B
"""
'''


def test_a_revision_is_read_with_its_manifests_and_data(tmp_path: Path) -> None:
    """The committed files are read, of the directories that hold QVR files."""
    repository = tmp_path / "repository"
    kept = {
        "docs/ccg/qvr.toml": "[package]\n",
        "docs/ccg/ccg/lexicon.qvr": "object A : FinSet 2\n",
        "demos/candidate-a.json": "{}\n",
        "demos/page [draft].qvr.md": "a page\n",
    }
    left = {
        "grammars/schema.json": "{}\n",
        "docs/ccg/build.py": "",
        "tests/dsl/test_a.py": _TEST_FILE,
    }
    for name, text in {**kept, **left}.items():
        (repository / name).parent.mkdir(parents=True, exist_ok=True)
        (repository / name).write_text(text)
    if sys.platform == "emscripten":
        from tests.packages._support import git as run_git

        run_git(repository, "init")
        run_git(repository, "config", "user.name", "a")
        run_git(repository, "config", "user.email", "a@example.org")
        run_git(repository, "add", "--all")
        run_git(repository, "commit", "-m", "one")
        run_git(repository, "tag", "one")
    else:
        git = ["git", "-C", str(repository)]
        author = ["-c", "user.name=a", "-c", "user.email=a@example.org"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run(
            [*git, *author, "-c", "commit.gpgsign=false", "commit", "-qm", "one"],
            check=True,
        )
        subprocess.run([*git, "tag", "one"], check=True)
    (repository / "docs/ccg/ccg/lexicon.qvr").write_text("object A : FinSet 3\n")
    (repository / "docs/later.qvr").write_text("object B : FinSet 2\n")
    tree = tmp_path / "tree"
    extract_revision("one", tree, repository)
    read = {
        path.relative_to(tree).as_posix(): path.read_text()
        for path in tree.rglob("*")
        if path.is_file()
    }
    assert read == kept
    programs = tmp_path / "programs"
    extract_test_programs("one", programs, repository)
    written = {
        path.relative_to(programs).as_posix(): path.read_text()
        for path in programs.rglob("*.qvr")
    }
    assert written == {
        "tests/dsl/test_a_line_1_0.qvr": "object A : FinSet 2\nprogram p : A -> A\n",
        "tests/dsl/test_a_line_7_1.qvr": "export program q : B -> B\n",
    }


def test_a_refusal_is_of_the_file_its_reason_names(tmp_path: Path) -> None:
    """A module that does not resolve leaves the rest of its batch migrated."""
    (tmp_path / "good.qvr").write_text("object A : FinSet 2\n")
    (tmp_path / "lost.qvr").write_text("import absent.module as absent\n")
    names = ("good.qvr", "lost.qvr")
    (refused,) = migrate_unit(tmp_path, names, "v0.97.0", 60)
    assert refused.path == "lost.qvr" and not refused.unfinished
    assert "does not resolve" in refused.reason
    assert not refused.reason.startswith(str(tmp_path))


def test_files_that_import_each_other_stay_in_one_shard(tmp_path: Path) -> None:
    (tmp_path / "lib").mkdir()
    (tmp_path / "pack" / "src").mkdir(parents=True)
    (tmp_path / "pack" / "qvr.toml").write_text("")
    texts = {
        "alone.qvr": "",
        "lib/base.qvr": "",
        "pack/src/a.qvr": "",
        "pack/src/b.qvr": "",
        "user.qvr": "import lib.base as base\n",
    }
    for name, text in texts.items():
        (tmp_path / name).write_text(text)
    units = import_units(tmp_path)
    assert units == [
        ("alone.qvr",),
        ("lib/base.qvr", "user.qvr"),
        ("pack/src/a.qvr", "pack/src/b.qvr"),
    ]
    parts = [shard(units, f"{index}/2") for index in (1, 2)]
    assert parts == [[units[0], units[2]], [units[1]]]
    assert shard(units, "1/1") == units
    for part in ("0/2", "3/2", "2", "a/b"):
        with pytest.raises(ValueError, match="is no part"):
            shard(units, part)


@pytest.mark.parametrize(
    ("before", "after", "found"),
    [
        (1, 1.0, "of kind int"),
        (True, 1, "of kind bool"),
        (torch.tensor([1, 2]), torch.tensor([1, 3]), "entry 1 of the value"),
        (torch.tensor([1.0]), torch.tensor(1.0), "shape [1] and []"),
        (1.0, 1.0 + 1e-9, "the value is 1.0"),
        (1.0, 1.0 + 1e-14, ""),
        (float("nan"), float("nan"), ""),
        (float("nan"), 1.0, "NaN"),
        ({"a": 1}, {"a": 2}, "a of fields of the value"),
        ((1, 2), (1,), "2 items and 1"),
        (1j, torch.tensor(1j), ""),
        (torch.tensor(3), 3, ""),
    ],
)
def test_values_are_compared_by_kind_shape_and_entry[T](
    before: T, after: T, found: str
) -> None:
    detail = difference(encode(before, {}), encode(after, {}), tolerance=1e-12)
    assert found in detail and bool(found) == bool(detail)


@pytest.mark.parametrize(
    "value", [torch.tensor([[1, 2]]), torch.tensor([1 + 2j]), torch.tensor(True), 0.1]
)
def test_a_draw_is_read_back_as_it_was_written[T](value: T) -> None:
    text = encode(value, {})
    assert encode(decode(text), {}) == text


def test_inputs_are_read_off_the_types() -> None:
    entry = _entry(
        """object Out : Real 1
object Row : FinSet 2

program p(n : Nat, b : Bool, i : Fin 4, r : {a : Real, k : Int}, m : Real[Fin 2, Fin 2]) : Unit -> Out
    let x <- sample Normal(loc=m[0, 1], scale=1.0)
    return x
"""
    )
    inputs = program_inputs(entry, STYLES[0])
    assert inputs["n"] == 3 and inputs["b"] is True and inputs["i"] == 1
    assert inputs["r"] == {"a": 0.375, "k": 3}
    definite = InputStyle(reals="definite", integers="positions", extent=3)
    filled = program_inputs(entry, definite)
    assert filled["n"] == 1
    matrix = torch.tensor(filled["m"])
    assert torch.linalg.eigvalsh(matrix).min() > 0
    simplex = InputStyle(reals="simplex", integers="counts", extent=3)
    rows = torch.tensor(program_inputs(entry, simplex)["m"])
    torch.testing.assert_close(rows.sum(-1), torch.ones(2))


def test_a_type_without_a_synthesized_value_is_named() -> None:
    with pytest.raises(InputError, match="no value of T is synthesized"):
        type_input(TypeVariable(name="T"), STYLES[0], {})
