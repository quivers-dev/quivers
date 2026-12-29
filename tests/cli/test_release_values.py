"""The comparison of a program's values at two releases.

Both sides run under the working release here, on sources that differ by hand,
so each kind of difference is seen to be reported. The comparison with an
earlier release's environment is the command
`tests.cli.release_values.compare_releases`.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
import tomllib
from itertools import chain
from pathlib import Path
from unittest import mock

import pytest
import torch

from quivers.cli import main as qvr
from quivers._values import HeldValue
from quivers.dsl import loads
from quivers.modeling.model import Model
from quivers.qiec.axis_data import ModuleDeclarations
from quivers.qiec.families import FAMILIES
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.tensor_kernels import SingularSystem
from quivers.qiec.types import UNIT
from tests.cli.release_values import compare_releases, read_programs
from tests.cli.release_values.compare_releases import (
    EXPORTED,
    MEMBER,
    NO_COUNTERPART,
    NOT_RUN,
    OUTSIDE,
    PIECE_REFUSED,
    REFUSED_BEFORE,
    REFUSED_BY_ROW,
    REFUSED_UNNAMED,
    REPOSITORY,
    Accepted,
    Batches,
    Change,
    Domain,
    Finding,
    Listed,
    Release,
    Rounded,
    Unfetched,
    accepted,
    compare,
    compare_file,
    compare_migrated,
    compare_program,
    copy_sources,
    entries_to_write,
    extract_paths,
    extract_revision,
    extract_test_programs,
    failed,
    fetch_packages,
    held_texts,
    import_units,
    locked_packages,
    main,
    migrate,
    miscounted,
    previous_release,
    reading_times,
    report,
    run_difference,
    shard,
    source_files,
    unseen_controls,
    with_accepted,
    with_packages,
    within_callers,
    working_release,
)
from tests.cli.release_values.compiled_densities import GENERATED, reached_sites
from tests.cli.release_values.law_domains import (
    PREDICATES,
    UNASKED,
    family_laws,
    outside_domain,
    satisfies,
)
from tests.cli.release_values import migrate_programs
from tests.cli.release_values.migrate_programs import migrate_unit
from tests.cli.release_values.previous_release import latest_release, release_tags
from tests.cli.release_values.program_inputs import (
    STYLES,
    SUPPORTED,
    InputError,
    InputStyle,
    program_inputs,
    program_plans,
    scan_extents,
    type_input,
)
from tests.cli.release_values.read_programs import ProgramReader
from tests.cli.release_values.records import (
    DrawRecord,
    FileRecord,
    ProgramRecord,
    RunRecord,
    decode,
    difference,
    encode,
)
from tests.cli.release_values.rounding import machine_name
from tests.cli.release_values.seconds import (
    Measured,
    Side,
    divide,
    measured,
    with_records,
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
    for line in (
        "agrees: 1, differs: 8, not compared: 3",
        f"  {NO_COUNTERPART}: 1",
        f"  {NOT_RUN}: 1",
        f"  {REFUSED_BEFORE}: 1",
    ):
        assert line in text.splitlines()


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
    record = ProgramReader(module, {}, Path("unused"), ()).fresh(module.entries[0], 1)
    assert record.unfinished and record.reason == "it exceeded 1 seconds"
    assert not record.runs


def test_an_exported_commit_migrates_and_runs_programs(tmp_path: Path) -> None:
    """The export holds all that the working release needs to run."""
    exported, before = tmp_path / "exported", tmp_path / "before"
    extract_paths("HEAD", EXPORTED, exported, REPOSITORY)
    before.mkdir()
    (before / "good.qvr").write_text(_HALVED)
    (found,) = compare_migrated(
        before,
        "v0.97.0",
        previous=PREVIOUS,
        working=working_release(exported),
        work=tmp_path,
    )
    assert (found.outcome, found.detail) == ("agrees", "6 runs")


_LAWS = family_laws(FAMILIES)


@pytest.mark.parametrize(
    ("family", "arguments", "found"),
    [
        ("Categorical", {"probs": torch.tensor([0.5, 0.5])}, None),
        ("Categorical", {"probs": torch.tensor([0.1] * 10)}, None),
        ("Categorical", {"probs": torch.tensor([1.0, 1.0])}, ("probs", "simplex")),
        ("Categorical", {"probs": (0.5, 0.75)}, ("probs", "simplex")),
        (
            "Categorical",
            {"probs": torch.tensor([[0.5, 0.5], [0.9, 0.2]])},
            ("probs", "simplex"),
        ),
        ("Categorical", {"logits": torch.tensor([1.0, 1.0])}, None),
        ("Normal", {"loc": -1.0, "scale": 0.0}, ("scale", "positive")),
        ("Normal", {"loc": -1.0, "scale": 0.5}, None),
        ("Elsewhere", {"scale": 0.0}, None),
    ],
)
def test_an_argument_outside_its_law_is_named(
    family: str, arguments: dict[str, HeldValue], found: tuple[str, str] | None
) -> None:
    assert outside_domain(family, arguments, _LAWS) == found


_INSIDE_AND_OUTSIDE: dict[str, tuple[HeldValue, HeldValue]] = {
    "boolean": (1.0, 0.5),
    "corr_cholesky": (
        torch.tensor([[1.0, 0.0], [0.6, 0.8]]),
        torch.tensor([[1.0, 0.0], [0.5, 1.0]]),
    ),
    "one_hot": (torch.tensor([0.0, 1.0]), torch.tensor([0.5, 0.5])),
    "category_logits": (
        torch.tensor([0.25, -torch.inf]),
        torch.tensor([[0.25, -torch.inf], [-torch.inf, -torch.inf]]),
    ),
    "integer": (-2, 0.5),
    "nonnegative": (0.0, -1.0),
    "nonnegative_integer": (0, 1.5),
    "positive": (0.5, 0.0),
    "real": (-1.0, float("inf")),
    "extended_real": (float("inf"), float("nan")),
    "simplex": (torch.tensor([0.25, 0.75]), torch.tensor([1.25, -0.25])),
    "simplex_open": (torch.tensor([0.25, 0.75]), torch.tensor([0.0, 1.0])),
    "unit_interval": (1.0, 1.5),
    "unit_interval_half_open": (0.0, 1.0),
    "unit_interval_open": (0.5, 0.0),
    "unit_interval_open_left": (1.0, 0.0),
    "lower_cholesky": (
        torch.tensor([[1.0, 0.0], [0.5, 1.0]]),
        torch.tensor([[1.0, 0.5], [0.0, 1.0]]),
    ),
    "positive_definite": (
        torch.tensor([[1.0, 0.5], [0.5, 1.0]]),
        torch.tensor([[1.0, 2.0], [2.0, 1.0]]),
    ),
    "complex_lower_cholesky": (
        torch.tensor([[1.0, 0.0], [1j, 1.0]]),
        torch.tensor([[1j, 0.0], [1j, 1.0]]),
    ),
    "complex_symmetric": (
        torch.tensor([[1j, 2j], [2j, 1.0]]),
        torch.tensor([[1.0, 1j], [-1j, 1.0]]),
    ),
    "hermitian_positive_definite": (
        torch.tensor([[1.0, 0.5j], [-0.5j, 1.0]]),
        torch.tensor([[1.0, 0.5j], [0.5j, 1.0]]),
    ),
}
"""A value inside each constraint and one outside it."""


def test_every_constraint_a_family_states_is_asked() -> None:
    """A constraint that is new is no longer satisfied by anything."""
    stated = {name for laws in _LAWS.values() for name in laws.values()}
    unasked = {"bijection", "complex", "dependent", "numeric", "sampleable"}
    assert UNASKED == unasked
    assert stated <= PREDICATES.keys() | unasked
    assert _INSIDE_AND_OUTSIDE.keys() == PREDICATES.keys()
    for name, values in _INSIDE_AND_OUTSIDE.items():
        laws = {"Law": {"x": name}}
        inside, outside = (outside_domain("Law", {"x": x}, laws) for x in values)
        assert inside is None and outside == ("x", name)
    for name in ("category_logits", "simplex", "positive_definite"):
        assert not satisfies(name, torch.tensor(1.0))
    with pytest.raises(ValueError, match="'triangular' has no predicate"):
        satisfies("triangular", torch.tensor(1.0))


@pytest.mark.parametrize("family", ["Categorical", "Multinomial", "OneHotCategorical"])
def test_each_logits_row_has_a_finite_maximum(family: str) -> None:
    """Check the candidate's law on records from either runtime."""
    assert outside_domain(family, {"logits": (0.5, -torch.inf)}, _LAWS) is None
    for invalid in (
        torch.empty(0),
        torch.tensor([0.0, torch.inf]),
        torch.tensor([torch.nan, 0.0]),
        torch.tensor([[0.0, 1.0], [-torch.inf, -torch.inf]]),
    ):
        assert outside_domain(family, {"logits": invalid}, _LAWS) == (
            "logits",
            "category_logits",
        )


def test_every_constraint_has_inputs_inside_it() -> None:
    """Some style gives a square matrix and a row that each constraint admits."""
    found: set[str] = set()
    for element in ("Real", "Complex", "Int"):
        entry = _entry(
            f"object Start : FinSet 1\nobject Out : Real 1\n\n"
            f"program p(m : {element}[Fin 3, Fin 3]) : Start -> Out\n"
            "    let x <- sample Normal(loc=0.0, scale=1.0)\n    return x\n"
        )
        supports = [STYLES[0].with_(reals=filling) for filling in SUPPORTED.values()]
        for style in (*program_plans(entry), *supports):
            dtype = torch.float64 if element == "Real" else None
            value = torch.tensor(program_inputs(entry, style)["m"], dtype=dtype)
            matrix = {"complex_lower_cholesky", "complex_symmetric"}
            matrix.add("hermitian_positive_definite")
            for name in PREDICATES:
                if (name in matrix) == (element == "Complex"):
                    found |= {name} if satisfies(name, value) else set()
    assert found == PREDICATES.keys()


_MIXTURE = """object Start : FinSet 1
object Out : Real 1

program chosen(p : Real[Fin 3], s : Real[Fin 2, Fin 2]) : Start -> Out
    let x : Start <- sample Categorical(probs=p)
    let y <- sample MultivariateNormal(loc=[0.0, 0.0], covariance_matrix=s)
    return y[0]
"""


def test_inputs_inside_every_law_are_found_together() -> None:
    """Each tensor is filled as its own law asks, where no one filling does."""
    entry = _entry(_MIXTURE)
    module = loads(_MIXTURE).qiec
    assert module is not None
    record = ProgramReader(module, _LAWS, Path("unused"), ()).fresh(entry, 60)
    assert record.runs and not any(run.outside for run in record.runs), record.reason
    assert {run.constraint for run in record.aside} <= {"simplex", "positive_definite"}


def test_one_factor_is_tried_alongside_two_covariances() -> None:
    module = loads("""object One : FinSet 1
object K : FinSet 3
object R : FinSet 2
object C : FinSet 3
object Value : Real 1
program p : One -> Value
    let S : K <- sample InverseWishart(df=6.0, scale_tril=L)
    let M <- sample MatrixNormal(loc=M0, row_covariance=U, col_covariance=V) [over=[R, C]]
    return S[0, 0]
export p
""").qiec
    assert module is not None
    reader = ProgramReader(module, _LAWS, Path("unused"), ())
    entry = module.entries[0]
    record = reader.fresh(entry, 60)
    assert record.runs and not any(run.outside for run in record.runs), record.reason
    run = record.runs[0]
    assert "L=factor" in run.style
    assert not reader.run(entry, run, repeat=True).failure


_CHOICE = """object Start : FinSet 1
object Out : Real 1

program chosen(p : Real[Fin 3]) : Start -> Out
    let x <- sample Normal(loc=p[0], scale=1.0)
    return x
"""


@pytest.mark.parametrize("always", [False, True])
def test_inputs_inside_the_law_are_preferred(
    always: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A program that writes another argument is still run and compared."""

    def run(
        self: ProgramReader, entry: ProgramEntry, given: RunRecord, *, repeat: bool
    ) -> RunRecord:
        if always or "simplex" not in given.style:
            return given.with_(outside="Categorical probs", constraint="simplex")
        return given

    monkeypatch.setattr(ProgramReader, "run", run)
    module = loads(_CHOICE).qiec
    assert module is not None
    record = ProgramReader(module, {}, Path("unused"), ()).fresh(module.entries[0], 60)
    assert record.runs and all(bool(run.outside) == always for run in record.runs)
    assert [run.constraint for run in record.aside] == ([] if always else ["simplex"])


def test_invalid_draws_are_replayed_alongside_valid_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The inputs of a program that draws one are outside its law by chance."""

    def run(
        self: ProgramReader, entry: ProgramEntry, given: RunRecord, *, repeat: bool
    ) -> RunRecord:
        assert not given.draws
        if given.seed in {0, 1, 2, 5}:
            return given.with_(
                draws=(DrawRecord(family="Normal", value="2.0"),),
                outside="Bernoulli probs",
                constraint="unit_interval",
            )
        return given.with_(value="0.5")

    monkeypatch.setattr(ProgramReader, "run", run)
    module = loads(_CHOICE).qiec
    assert module is not None
    reader = ProgramReader(module, {}, Path("unused"), ())
    before = reader.fresh(module.entries[0], 60)
    assert [record.seed for record in before.runs] == [0, 1, 2, 3, 4, 6]
    refusal = "Bernoulli probs must be a number from zero to one"
    after = before.with_(
        runs=tuple(
            record.with_(failure=refusal) if record.outside else record
            for record in before.runs
        )
    )
    assert (
        "rejected 3 inputs outside a law: Bernoulli probs"
        in compare_program(before, after)[1]
    )
    wrong = after.with_(runs=(*after.runs[:-1], after.runs[-1].with_(value="0.6")))
    assert "value is 0.5 and 0.6" in compare_program(before, wrong)[1]
    partial = after.with_(runs=(before.runs[0], *after.runs[1:]))
    assert (
        "some inputs outside a law were accepted" in compare_program(before, partial)[1]
    )


_LABELED = """object Out : Real 1
object Start : FinSet 1

family Subject : Type
    constructor Ann : Subject
    constructor Bo : Subject

program labeled(y : Real[Subject]) : Start -> Out
    let x <- sample Normal(loc=0.0, scale=1.0)
    score fit = sum over s : Subject. y[s]
    return x
"""


def test_data_is_labeled_by_the_coordinates_of_its_axes() -> None:
    module = loads(_LABELED).qiec
    assert module is not None
    (entry,) = module.entries
    inputs = program_inputs(entry, STYLES[0], ModuleDeclarations(module))
    assert inputs["y"] == {
        "dims": ["Subject"],
        "coords": {"Subject": ["Ann", "Bo"]},
        "data": [0.375, 0.625],
    }
    assert ProgramReader(module, _LAWS, Path("unused"), ()).fresh(entry, 60).runs


_OPEN = """object Out : Real 1
object Start : FinSet 1

program open[n : Nat, k : Nat](w : Real[Fin 7], m : Real[Fin n, Fin k]) : Start -> Out
    let x <- sample Normal(loc=w[0], scale=1.0)
    return x
"""


def test_open_axes_are_given_lengths_of_their_own() -> None:
    entry = _entry(_OPEN)
    given = {tuple(style.extents.values()) for style in program_plans(entry)}
    assert (2, 7) in given and (7, 2) in given


def test_a_release_reads_its_own_locks(tmp_path: Path) -> None:
    """The copy leaves out the locks and the build of the release before."""
    before = tmp_path / "before"
    for name in ("app/qvr.lock", "app/.qvr/packages/a.qvr", "app/app.qvr"):
        (before / name).parent.mkdir(parents=True, exist_ok=True)
        (before / name).write_text("")
    (before / "app" / "qvr.toml").write_text('[package]\nname = "app"\n')
    copy = with_packages(before, tmp_path / "copy", WORKING)
    copied = {str(p.relative_to(copy)) for p in copy.rglob("*") if p.is_file()}
    assert copied == {"app/app.qvr", "app/qvr.toml"}


def test_another_release_than_the_named_one_is_refused(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    with pytest.raises(SystemExit):
        main(["--previous", sys.executable, "--from", "v0.1.0", str(tmp_path)])
    assert "and not v0.1.0" in capsys.readouterr().err


def test_the_previous_release_is_tagged_on_another_commit(tmp_path: Path) -> None:
    """A release the chain names early, and the one checked out, are passed over."""
    origin, clone = tmp_path / "origin", tmp_path / "clone"
    git = ["git", "-c", "user.name=a", "-c", "user.email=a@example.org"]
    git += ["-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]
    subprocess.run([*git, "init", "-q", str(origin)], check=True)
    for name in ("v0.9.0", "v0.10.0"):
        commit = ["commit", "-q", "--allow-empty", "-m", name]
        subprocess.run([*git, "-C", str(origin), *commit], check=True)
        subprocess.run([*git, "-C", str(origin), "tag", "-am", name, name], check=True)
    subprocess.run([*git, "-C", str(origin), "tag", "notes"], check=True)
    subprocess.run([*git, "clone", "-q", str(origin), str(clone)], check=True)
    tags = release_tags(clone)
    assert set(tags) == {"v0.9.0", "v0.10.0"}
    chain = ("v0.9.0", "v0.10.0", "v0.11.0", "HEAD")
    assert latest_release(chain, tags, "another") == "v0.10.0"
    assert latest_release(chain, tags, tags["v0.10.0"]) == "v0.9.0"
    with pytest.raises(ValueError, match="no release is tagged"):
        latest_release(("v0.11.0", "HEAD"), tags, "another")


def test_a_package_that_is_not_fetched_leaves_nothing_compared(tmp_path: Path) -> None:
    """Its cause is told, and it is no difference between values."""
    (tmp_path / "loose").mkdir()
    (tmp_path / "loose" / "qvr.toml").write_text('[package]\nname = "loose"\n')
    fetch_packages(tmp_path, Release(python="no-such-python", path=()))
    (tmp_path / "loose" / "qvr.toml").write_text('[dependencies]\ngrammar = "1"\n')
    with pytest.raises(Unfetched, match="nothing was compared.*loose/qvr.toml"):
        fetch_packages(tmp_path, WORKING)


def test_releases_that_resolve_other_packages_leave_nothing_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = tmp_path / "before"
    before.mkdir()
    (before / "qvr.toml").write_text('[dependencies]\ngrammar = "0.3"\n')
    lock = """[[package]]
name = "grammar"
version = "{version}"
source = "registry"

[[package]]
name = "near"
version = "{version}"
source = "path"
"""
    (before / "qvr.lock").write_text(lock.format(version="0.3.0"))
    assert locked_packages(before) == {"qvr.lock": (("grammar", "0.3.0"),)}

    def fetched(version: str) -> None:
        def fetch(root: Path, release: Release) -> None:
            (root / "qvr.lock").write_text(lock.format(version=version))

        monkeypatch.setattr(compare_releases, "fetch_packages", fetch)

    fetched("0.3.0")
    with_packages(before, tmp_path / "same", WORKING)
    fetched("0.3.1")
    with pytest.raises(Unfetched, match="qvr.lock to other packages.*0.3.1"):
        with_packages(before, tmp_path / "other", WORKING)


_CHANGE = Change(
    file="a.qvr",
    program="p",
    difference="the value is 1 and 2",
    reason="the axes were read in the wrong order",
    row="selection_order",
)
_MISSING = Listed(cause="no parse", reason="it needs a sentence", programs=("a.qvr p",))
_DOMAIN = Domain(
    constraint="simplex", reason="it divided by the sum", row="simplex_literals"
)


@pytest.mark.parametrize(
    ("outcome", "detail", "expected"),
    [
        ("differs", "the value is 1 and 2 (seed 0)", "changed"),
        ("differs", "the value is 1 and 3 (seed 0)", "differs"),
        ("agrees", "6 runs", "differs"),
        ("not compared", "it has no runs", "differs"),
        ("unfinished", "it exceeded 900 seconds", "unfinished"),
    ],
)
def test_a_recorded_change_covers_its_own_difference(
    outcome: str, detail: str, expected: str
) -> None:
    """An entry passes nothing else, and fails once the value is back."""
    given = Accepted(change=(_CHANGE,))
    other = Finding(path="b.qvr", program="p", outcome="differs")
    found = Finding(path="a.qvr", program="p", outcome=outcome, detail=detail)
    marked, untouched = with_accepted([found, other], given)
    assert marked.outcome == expected and detail in marked.detail
    assert untouched == other
    assert with_accepted([other], given) == [other]
    renamed = Finding(path="a.qvr", program="q", outcome="agrees")
    assert [item.program for item in failed(with_accepted([renamed], given))] == ["p"]


@pytest.mark.parametrize(
    ("cause", "passes"),
    [(PIECE_REFUSED, True), (REFUSED_BEFORE, False), (REFUSED_BY_ROW, False)]
    + [(name, False) for name in (REFUSED_UNNAMED, NOT_RUN, NO_COUNTERPART, "")],
)
def test_a_program_with_no_comparison_fails_unless_it_is_listed(
    cause: str, passes: bool
) -> None:
    found = Finding(
        path="a.qvr",
        program="p",
        outcome="not compared",
        detail="no parse",
        cause=cause,
    )
    assert (failed([found]) == []) == passes
    (listed,) = with_accepted([found], Accepted(uncompared=(_MISSING,)))
    assert failed([listed]) == [] and "it needs a sentence" in listed.detail
    if cause:
        assert report([listed]).endswith(f"  {cause}, as listed: 1")
    for other in (found.with_(detail="another"), found.with_(outcome="agrees")):
        marked = with_accepted([other], Accepted(uncompared=(_MISSING,)))
        assert failed(marked) == marked and marked[0].outcome == "differs"


def test_an_input_only_the_previous_release_accepts_is_counted() -> None:
    """It is no failure where a row is named, and it is never silent."""
    run = RunRecord(style="counts", seed=0, value="1")
    apart = run.with_(outside="Categorical probs", constraint="simplex")
    before = FileRecord(
        path="a.qvr", programs=(ProgramRecord(name="p", runs=(run,), aside=(apart,)),)
    )

    def finding(aside: RunRecord) -> Finding:
        program = ProgramRecord(name="p", runs=(run,), aside=(aside,))
        (found,) = compare_file(before, before.with_(programs=(program,)), None)
        assert found.outcome == "agrees"
        return found

    assert finding(apart).outside == {}
    assert finding(apart.with_(value="2")).outside.keys() == {"simplex"}
    found = finding(apart.with_(failure="off the simplex"))
    (named,) = with_accepted([found], Accepted(domain=(_DOMAIN,)))
    assert named.outcome == "agrees" and failed([named]) == []
    text = report([named])
    assert f"{OUTSIDE}: a.qvr p: Categorical probs: off the simplex" in text
    assert "(row simplex_literals)" in text and text.endswith(f"  {OUTSIDE}: 1")
    (unnamed,) = with_accepted([found], Accepted())
    assert failed([unnamed]) == [unnamed] and "names a row" in unnamed.detail


def test_the_number_compared_is_the_pinned_one() -> None:
    """A program that is lost in one file is not made up for in another."""
    found = [
        Finding(path=f"{file}.qvr", program=program, outcome=outcome)
        for file, program, outcome in (
            ("a", "p", "agrees"),
            ("a", "q", "changed"),
            ("b", "p", "differs"),
            ("c", "p", "no program"),
        )
    ]
    files = ("a.qvr", "b.qvr", "c.qvr")
    given = Accepted(compared={"a.qvr": 2, "b.qvr": 1, "elsewhere.qvr": 4})
    assert miscounted(found, given, files) == []
    assert miscounted(found[1:], given, files) == [
        "a.qvr: 1 programs are compared, and 2 are pinned"
    ]
    another = found[2].with_(program="r")
    assert miscounted([*found[1:], another], given, files) == [
        "a.qvr: 1 programs are compared, and 2 are pinned",
        "b.qvr: 2 programs are compared, and 1 are pinned",
    ]
    assert miscounted(found[:3], given, files) == ["c.qvr: nothing is found of it"]
    assert miscounted(found, Accepted(compared={"a.qvr": 2}), files) == [
        "b.qvr: 1 programs are compared, and 0 are pinned"
    ]


def test_what_a_part_lacks_is_written_as_entries(tmp_path: Path) -> None:
    """They are pasted into the release's file, which wants a reason for each."""
    refused = "the runtime refuses it: KeyError: 'x'"
    found = [
        Finding(path="a.qvr", program="p", outcome="agrees"),
        Finding(
            path="b.qvr",
            program="q",
            outcome="not compared",
            detail='no "x" parses',
            cause=NOT_RUN,
        ),
        Finding(
            path="c.qvr",
            program="",
            outcome="not compared",
            detail="the previous release refuses the file: no",
            cause=REFUSED_BEFORE,
        ),
        Finding(path="d.qvr", program="r", outcome="agrees", uncompiled=refused),
        Finding(
            path="d.qvr",
            program="r",
            outcome=MEMBER,
            detail="its checked form is another at the working release",
        ),
    ]
    text = entries_to_write(found, Accepted())
    file = tmp_path / "v0.98.0.toml"
    file.write_text(text)
    with pytest.raises(ValueError, match="an entry has an empty field"):
        accepted("v0.98.0", tmp_path)
    file.write_text(text.replace('reason = ""', 'reason = "it needs a sentence"'))
    given = accepted("v0.98.0", tmp_path)
    assert given.compared == {"a.qvr": 1, "d.qvr": 1}
    assert failed(found) == found[1:]
    assert not failed(with_accepted(found, given))
    assert not miscounted(found, given, ("a.qvr", "d.qvr"))
    assert entries_to_write(with_accepted(found, given), given) == ""


_DENSE = Finding(path="a.qvr", program="p", outcome="agrees", runtime="compiled")
_GAP = Listed(
    cause="takes no weights", reason="no kernel is there", programs=("a.qvr p",)
)


def test_a_program_without_a_tensor_program_fails_unless_it_is_listed() -> None:
    """An entry holds of its own cause, and fails once the density is there."""
    gap = _DENSE.with_(uncompiled="the runtime refuses it: it takes no weights here")
    assert failed([_DENSE]) == [] and failed([gap]) == [gap]
    given = Accepted(uncompiled=(_GAP,))
    (listed,) = with_accepted([gap], given)
    assert failed([listed]) == [] and listed.outcome == "agrees"
    for other in (_DENSE, gap.with_(uncompiled="the runtime refuses it: KeyError")):
        (marked,) = with_accepted([other], given)
        assert failed([marked]) == [marked] and marked.outcome == "differs"
    worse = gap.with_(outcome="differs", detail="the value is 1 and 2")
    (marked,) = with_accepted([worse], given)
    assert failed([marked]) == [marked]
    gone = _DENSE.with_(program="q")
    assert [item.program for item in failed(with_accepted([gone], given))] == ["p"]


def test_a_generated_program_is_covered_by_the_program_that_calls_it() -> None:
    made = Finding(
        path="a.qvr",
        program="p.step",
        outcome="agrees",
        uncompiled=GENERATED,
        within=("p",),
    )
    assert failed(within_callers([_DENSE, made])) == []
    lacking = _DENSE.with_(uncompiled="the runtime refuses it")
    for caller in (
        _DENSE.with_(outcome="differs"),
        _DENSE.with_(path="b.qvr"),
        _DENSE.with_(program="q"),
        _DENSE.with_(runtime="checked"),
        lacking,
    ):
        assert made in failed(within_callers([caller, made]))
    assert within_callers([_DENSE, lacking]) == [_DENSE, lacking]


def test_a_changed_member_fails_unless_it_is_listed() -> None:
    """A computation that is gone, new or another is each a finding."""
    before = FileRecord(
        path="a.qvr", generated={"same": "1", "gone": "2", "other": "3"}
    )
    after = before.with_(generated={"same": "1", "new": "2", "other": "4"})
    found = list(compare_file(before, after, None))
    members = [item for item in found if item.outcome == MEMBER]
    assert {item.program: item.detail.split()[4] for item in members} == {
        "gone": "gone",
        "new": "new",
        "other": "another",
    }
    assert failed(found) == members
    entry = Listed(
        cause="is new", reason="a step", programs=("a.qvr new", "a.qvr other")
    )
    marked = with_accepted(found, Accepted(member=(entry,)))
    assert [item.program for item in failed(marked)] == ["gone", "other"]
    same = list(compare_file(before, before, None))
    assert failed(same) == []
    stale = failed(with_accepted(same, Accepted(member=(entry,))))
    assert {item.program for item in stale} == {"new", "other"}


def test_two_releases_agree_by_the_measure_that_two_runtimes_do() -> None:
    """The releases may run on two processors, whose last places differ."""
    run = RunRecord(
        style="stated",
        seed=0,
        value="0.0",
        log_joint="1.0",
        compiled="1.0",
        runtime="compiled",
    )
    for field in ("log_joint", "compiled"):
        moved = run.with_(**{field: "1.0000000001"})
        measured = moved.with_(rounding=2e-10)
        assert "density is 1.0 and" in run_difference(run, moved)
        assert run_difference(run, measured) == ""
        assert run_difference(run.with_(rounding=2e-10), moved) == ""
        assert run_difference(run, moved.with_(rounding=0.9e-10))
        assert run_difference(run, moved.with_(rounding=2e-9))
    assert run_difference(run, run.with_(value="1e-10", rounding=2e-10))


def test_agreement_by_rounding_alone_is_listed_with_its_distances() -> None:
    """A runtime that loses a digit moves the distance that is recorded."""
    close = _DENSE.with_(apart=2e-10, spread=9e-10)
    assert failed([close]) == [close]
    assert "a.qvr p: 2.0e-10 apart" in report([close])
    entry = Rounded(
        program="a.qvr p",
        apart=2e-10,
        spread=9e-10,
        machine=machine_name(),
        reason="two places coincide",
    )
    given = Accepted(rounded=(entry,))
    assert failed(with_accepted([close], given)) == []
    for other in (
        _DENSE,
        close.with_(apart=5e-10),
        close.with_(spread=2e-9),
        close.with_(spread=4e-10),
    ):
        (marked,) = with_accepted([other], given)
        assert failed([marked]) == [marked] and "listed as" in marked.detail
        assert marked.detail.count(entry.machine) == 2
    text = entries_to_write([close], Accepted(compared={"a.qvr": 1}))
    written = tomllib.loads(text)["rounded"]
    assert written == [{**entry.model_dump(), "reason": ""}]


_REACHED = {
    "a static size that no input has": """object Trial : FinSet 1
object Value : Real 1
program law[n : Nat](scale : Real) : Trial -> Value
    let x : n <- sample Normal(loc=0.0, scale=scale)
    return sum(x)
""",
    "a static size": """object Trial : FinSet 1
object Value : Real 1
program law[n : Nat](x : Real[Fin n], y : Real[Fin n]) : n -> Value
    let b <- sample Normal(loc=0.0, scale=1.0)
    observe y : n <- Normal(loc=b * x, scale=0.5)
    return b
""",
    "a draw inside a call": """object Trial : FinSet 1
object Value : Real 1
program inner(m : Real) : Trial -> Value
    let y <- sample Normal(loc=m, scale=1.0)
    return y
program outer : Trial -> Value
    let a <- program inner(0.5)
    let b <- program inner(a)
    return a + b
export outer
""",
    "a learned kernel": """object In : Real 2
object Out : Real 1
morphism kernel : In -> Out ~ Normal
program p : In -> Out
    let y <- sample kernel
    return y
export p
""",
    "an observed one-hot vector": """object Trial : FinSet 1
object Value : Real 1
program p(y : Int[Fin 3]) : Trial -> Value
    let x <- sample Normal(loc=0.0, scale=1.0)
    observe y <- OneHotCategorical(probs=[0.25, 0.25, 0.5])
    return x
export p
""",
    "an observed point of the simplex": """object Trial : FinSet 1
object Value : Real 1
program p(y : Real[Fin 3]) : Trial -> Value
    let x <- sample Normal(loc=0.0, scale=1.0)
    observe y <- Dirichlet(concentration=[1.0, 2.0, 1.5])
    return x
export p
""",
}
"""A program for each way an input or a draw is handed to the tensor program."""


@pytest.mark.parametrize("held", _REACHED)
def test_the_tensor_program_is_reached(held: str, tmp_path: Path) -> None:
    """Each of these has a density in both runtimes, so neither is skipped."""
    path = tmp_path / "p.qvr"
    path.write_text(_REACHED[held])
    module = loads(_REACHED[held]).qiec
    assert module is not None
    entry = module.entries[-1]
    reader = ProgramReader(module, _LAWS, path, [entry.name])
    record = reader.fresh(entry, 60)
    assert record.runs, record.reason
    for run in record.runs:
        assert not run.failure and not run.outside, run.failure
        assert run.runtime == "compiled", run.uncompiled
        assert not difference(run.log_joint, run.compiled, tolerance=1e-12)


def test_a_tensor_program_that_is_lost_is_a_difference() -> None:
    old = RunRecord(style="one", seed=1, compiled="-1.0", runtime="compiled")
    lost = old.with_(runtime="checked")
    assert "no compiled log joint" in compare_releases.compiled_difference(old, lost)
    assert not compare_releases.compiled_difference(lost, old)


def test_an_accepted_entry_names_a_row_and_a_reason(tmp_path: Path) -> None:
    assert accepted("v0.97.0", tmp_path) == Accepted()

    def written(kind: str, entry: Change | Domain | Listed, **given: str) -> Accepted:
        fields = {name: getattr(entry, name) for name in entry.model_dump()}
        lines = [
            f"{name} = {list(text) if isinstance(text, tuple) else text!r}\n"
            for name, text in {**fields, **given}.items()
        ]
        (tmp_path / "v0.97.0.toml").write_text(f"[[{kind}]]\n" + "".join(lines))
        return accepted(
            "v0.97.0",
            tmp_path,
            changelog="## 0.98.0\nThe compiled runtime reads the axis\nit is given.\n## 0.97.0\n",
        )

    assert written("change", _CHANGE).change == (_CHANGE,)
    assert written("domain", _DOMAIN).domain == (_DOMAIN,)
    assert written("uncompared", _MISSING).uncompared == (_MISSING,)
    assert written("uncompiled", _MISSING).uncompiled == (_MISSING,)
    assert written("member", _MISSING).member == (_MISSING,)
    for kind, entry in (("change", _CHANGE), ("domain", _DOMAIN)):
        with pytest.raises(ValueError, match="no migration row is named 'none'"):
            written(kind, entry, row="none")
    for kind, entry in (("change", _CHANGE), ("uncompared", _MISSING)):
        with pytest.raises(ValueError, match="an entry has an empty field"):
            written(kind, entry, reason=" ")
    sentence = "The compiled runtime reads the axis it is given."
    (told,) = written("change", _CHANGE, row="", changelog=sentence).change
    assert told.told() == f"CHANGELOG: {sentence}"
    with pytest.raises(ValueError, match="no such sentence"):
        written("change", _CHANGE, row="", changelog="Unmentioned")
    for given in ({"row": ""}, {"changelog": sentence}):
        with pytest.raises(ValueError, match="names a row or a CHANGELOG sentence"):
            written("change", _CHANGE, **given)
    with pytest.raises(ValueError, match="an entry has an empty field"):
        written("domain", _DOMAIN, row="")
    written("change", _CHANGE)
    file = tmp_path / "v0.97.0.toml"
    file.write_text(file.read_text() * 2)
    with pytest.raises(ValueError, match="is there twice"):
        accepted("v0.97.0", tmp_path)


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


_BUILT = """HEAD = "object A : FinSet 2\\n"
TAIL = "program p : A -> A"
LATER = "one"
LATER = "two"
WHOLE = HEAD + TAIL
SUMMED = HEAD + "program q : A -> A"
PART = f"program r : {HEAD} -> A"
MADE = "program s : N -> A".replace("N", "A")
UNKNOWN = LATER + "program t : A -> A"
SAID = "program t : A -> A"
"""


def test_a_text_is_whole_or_a_piece_of_a_longer_one() -> None:
    """A sum that the file fixes is read whole, and the rest is in pieces."""
    texts = {
        text: piece
        for text, (_, piece) in held_texts(_BUILT).items()
        if "program" in text
    }
    head = "object A : FinSet 2\n"
    assert texts == {
        "program p : A -> A": False,
        head + "program p : A -> A": False,
        head + "program q : A -> A": False,
        "program q : A -> A": True,
        "program r : ": True,
        "program s : N -> A": True,
        "program t : A -> A": False,
    }


def test_a_refusal_is_of_the_file_its_reason_names(tmp_path: Path) -> None:
    """A module that does not resolve leaves the rest of its batch migrated."""
    (tmp_path / "good.qvr").write_text("object A : FinSet 2\n")
    (tmp_path / "lost.qvr").write_text("import absent.module as absent\n")
    names = ("good.qvr", "lost.qvr")
    (refused,) = migrate_unit(tmp_path, names, "v0.97.0", 60)
    assert refused.path == "lost.qvr" and not refused.unfinished
    assert refused.row == ""
    assert "does not resolve" in refused.reason
    assert not refused.reason.startswith(str(tmp_path))


def test_a_migrated_file_the_working_release_refuses_is_named(tmp_path: Path) -> None:
    """Its diagnostic is kept, and the files beside it are migrated once."""
    (tmp_path / "good.qvr").write_text("object A : FinSet 2\n")
    (tmp_path / "bad.qvr").write_text(
        "object Trial : FinSet 1\n"
        "object Value : Real 1\n"
        "program law(x : String) : Trial -> Value\n"
        "    let b <- sample Normal(loc=x, scale=1.0)\n"
        "    return b\n"
    )
    calls: list[tuple[str, ...]] = []

    def once(arguments: list[str]) -> int:
        calls.append(tuple(arguments))
        return qvr(arguments)

    with mock.patch.object(migrate_programs, "qvr", once):
        found = migrate_unit(tmp_path, ("good.qvr", "bad.qvr"), "v0.98.0", 60)
    assert [(item.path, item.unfinished) for item in found] == [("bad.qvr", False)]
    assert "bad.qvr:4:" in found[0].reason
    assert "'loc' of 'Normal' has type String" in found[0].reason
    assert str(tmp_path) not in found[0].reason
    assert len(calls) == 1


def test_a_refusal_carries_the_row_that_gives_it(tmp_path: Path) -> None:
    (tmp_path / "off.qvr").write_text(
        "object Trial : FinSet 1\n\n"
        "program p : Trial -> Trial\n"
        "    let c <- sample Categorical(probs=[0, 0, 0])\n"
        "    return c\n"
    )
    (refused,) = migrate_unit(tmp_path, ("off.qvr",), "v0.97.0", 60)
    assert refused.row == "simplex_literals", refused.reason


def test_the_slow_files_go_to_parts_of_their_own() -> None:
    """The longer of a part's two sides is what a job has to finish."""
    seconds = Measured(
        before=Side(rest=1.0, files={"a": 90.0, "b": 80.0}),
        after=Side(rest=1.0, files={"c": 70.0}),
    )
    units = [(name,) for name in "abcdefgh"]
    parts = divide(units, 3, seconds)
    assert sorted(chain(*parts)) == units
    assert [part[0] for part in parts] == [("a",), ("b",), ("c",)]
    loads = [
        max(map(sum, zip(*(seconds.of(unit) for unit in part), strict=True)))
        for part in parts
    ]
    assert max(loads) == 90.0
    assert parts == divide(units, 3, seconds)


def test_no_part_of_the_comparison_nears_its_time_limit() -> None:
    """A part has 26 minutes, and a runner may take a third longer than another."""
    workflow = (REPOSITORY / ".github" / "workflows" / "ci.yml").read_text()
    found = re.search(r"RELEASE_PARTS: (\d+)", workflow)
    assert found is not None
    kept = measured()
    assert kept.before.files
    assert kept.before.rest > 0
    named = sorted({*kept.before.files, *kept.after.files})
    # A release has about 3000 files, most of them texts of the tests.
    units = [(name,) for name in named] + [(f"other {n}",) for n in range(3000)]
    for part in divide(units, int(found[1]), kept):
        before, after = map(sum, zip(*(kept.of(unit) for unit in part), strict=True))
        assert max(before, after) <= 26 * 60 * 3 / 4, part[:3]


def test_a_run_replaces_the_seconds_of_the_files_it_read() -> None:
    kept = Side(rest=0.5, files={"gone": 5.0, "slow": 9.0, "other": 7.0})
    new = with_records(kept, {"slow": 1.0, "gone": 30.04, "short": 0.5})
    assert new == Side(rest=0.75, files={"gone": 30.0, "other": 7.0})
    assert with_records(kept, {}) == kept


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
    assert sorted(chain(*parts)) == units
    assert all(parts)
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
    with pytest.raises(InputError, match="no value of Unit is synthesized"):
        type_input(UNIT, STYLES[0], {})


@pytest.mark.parametrize(
    "source",
    [
        (
            Path(__file__).parents[1] / "transpile/fixtures/axes/matrix_kronecker.qvr"
        ).read_text(),
        """object Obs : Real 1
morphism prior : Obs -> Obs [role=kernel] ~ Normal
morphism likelihood : Obs -> Obs [role=kernel] ~ Normal
define chain = prior >> likelihood
program prog : Obs -> Obs
    let x <- apply chain
    return x
""",
        """
instance random : Random

distribution Shifted(loc : Real, scale : Real) [scale=positive] : Real
    define log_density(y : Real) : Real !{} =
        let z = (y - loc) / scale
        return -0.5 * z * z - log(scale) - 0.9189385332046727
    define sample() : Real !{random} =
        let e <- perform random.sample[Real](site("e"), Normal(scale=1.0, loc=0.0))
        return loc + scale * e

object Row : FinSet 3

object Values : Real 1

program fit(y : Real[Fin Row]) : Row -> Values
    let mu <- sample Shifted(loc=2.0, scale=0.25)
    observe y : Row <- Shifted(loc=mu, scale=2.0)
    return mu
export fit
""",
    ],
)
def test_replay_conditions_on_each_program_site(tmp_path: Path, source: str) -> None:
    path = tmp_path / "sample.qvr"
    path.write_text(source)
    module = loads(source).qiec
    assert module is not None
    (entry,) = module.entries
    reader = ProgramReader(module, _LAWS, path, [entry.name])
    record = reader.fresh(entry, 60)
    assert record.runs, record.reason
    repeated = reader.repeated(record, 60)
    assert len(repeated.runs) == len(record.runs)
    for first, second in zip(record.runs, repeated.runs, strict=True):
        assert first.draws == second.draws
        assert first.value == second.value
        for run in (first, second):
            assert run.runtime == "compiled", run.uncompiled
            assert not difference(run.log_joint, run.compiled, tolerance=1e-6)


def test_a_checked_callee_scores_the_sites_of_its_run(tmp_path: Path) -> None:
    source = """object In : Real 2
object Out : Real 1
program inner(x) : In -> Out
    let y <- sample Normal(loc=W, scale=1.0)
    return y
program outer : In -> Out
    let w <- sample Normal(loc=0.0, scale=1.0)
    let y <- inner(in) [W = w]
    return y
export outer
"""
    path = tmp_path / "calls.qvr"
    path.write_text(source)
    module = loads(source).qiec
    assert module is not None
    entry = next(item for item in module.entries if item.name == "outer")
    record = ProgramReader(module, _LAWS, path, ["outer"]).fresh(entry, 60)
    assert record.runs, record.reason
    for run in record.runs:
        assert run.runtime == "checked", run.uncompiled
        assert len(run.draws) == 2
        assert not difference(run.log_joint, run.compiled, tolerance=1e-12)


def test_a_tensor_runtime_scores_the_draws_over_the_last_axis() -> None:
    path = compare_releases.CONTROLS / "v0.97.0" / "last_axis_parameters.qvr"
    module = loads(path.read_text()).qiec
    assert module is not None
    (entry,) = module.entries
    record = ProgramReader(module, _LAWS, path, [entry.name]).fresh(entry, 60)
    assert record.runs, record.reason
    for run in record.runs:
        assert run.runtime == "compiled", run.uncompiled
        assert not difference(run.log_joint, run.compiled, tolerance=1e-12)


def test_a_change_cannot_excuse_a_current_runtime_disagreement() -> None:
    good = RunRecord(
        style="one", seed=1, log_joint="-1.0", compiled="-1.0", runtime="compiled"
    )
    bad = good.with_(compiled="-2.0")
    assert not compare_releases.compiled_difference(good, good)
    assert "compiled log joint density" in compare_releases.compiled_difference(
        good, bad
    )
    assert "no compiled log joint density" in compare_releases.compiled_difference(
        good, good.with_(runtime="", uncompiled="a refusal")
    )
    assert not compare_releases.runtimes_disagree([good])
    problem = compare_releases.runtimes_disagree([bad])
    assert "compiled log joint density is -2.0 and -1.0 on the machine" in problem
    finding = Finding(path="a.qvr", program="p", outcome="agrees", disagrees=problem)
    assert failed([finding]) == [finding]
    old = finding.with_(disagrees="", disagreed=problem)
    assert not failed([old])
    assert problem in report([old])


def test_only_class_observations_use_positions_for_legacy_int_data() -> None:
    entry = _entry("""object Row : FinSet 4
object Out : Int
program mix : Row -> Out
    observe y : Row <- Categorical(probs=[0.25, 0.75])
    observe counts : Row <- Poisson(rate=1.0)
    let total = sum(counts)
    return total
""")
    inputs = program_inputs(entry, STYLES[0])
    assert inputs["y"] == [1, 0, 1, 0]
    assert inputs["counts"] == [3, 1, 2, 5]


def test_generated_members_are_compared_by_checked_content(tmp_path: Path) -> None:
    source = """object Row : FinSet 3
object Class : FinSet 2
object Out : Real 1
program mix(pi : Real[Fin 2]) : Row -> Out
    marginalize z : Class <- Categorical(probs=pi)
        observe y : Row <- Normal(loc=1.0, scale=1.0)
    let total = sum(pi)
    return total
"""
    job = read_programs.Job(
        root=str(tmp_path), files=(), repeat=True, output="", seconds=60, laws={}
    )
    path = tmp_path / "mix.qvr"

    def members(text: str) -> dict[str, str]:
        path.write_text(text)
        record = read_programs.read_file(job, FileRecord(path=path.name))
        assert not record.reason
        return record.generated

    hashes = members(source)
    assert set(hashes) == {"mix.z_marginal"}
    assert members("\n" + source) == hashes
    assert members(source.replace("loc=1.0", "loc=2.0")) != hashes


def test_a_compiler_correction_cannot_cover_another_seeds_regression() -> None:
    old = RunRecord(
        style="one",
        seed=1,
        value="1",
        log_joint="-1.0",
        compiled="-2.0",
        runtime="compiled",
    )
    fixed = old.with_(compiled="-1.0")
    before = ProgramRecord(name="p", runs=(old, old.with_(seed=2)))
    after = ProgramRecord(name="p", runs=(fixed, fixed.with_(seed=2)))
    assert (
        "compiled log joint density is -2.0 and -1.0"
        in compare_program(before, after)[1]
    )
    wrong = after.with_(runs=(fixed, fixed.with_(seed=2, value="2")))
    assert "value is 1 and 2" in compare_program(before, wrong)[1]
    missing = after.with_(
        runs=(fixed, fixed.with_(seed=2, runtime="", compiled="null"))
    )
    assert "no compiled log joint" in compare_program(before, missing)[1]


def test_a_unit_mass_cycle_also_runs_at_contracting_learned_weights() -> None:
    source = """object Token : FinSet 1
object Weight : LogWeight

deduction Loop : Token -> Token [start=A, tolerance=0.15]
    atoms span, A, seed
    rule spin : span(I, J, A) |- span(I, J, A) #[learnable]
    lexicon
        "seed" : A = seed #[learnable]

program exact : Token -> Weight
    let value = parse_linear(Loop, sentence, 64)
    return value
"""
    module = loads(source).qiec
    assert module is not None
    reader = ProgramReader(module, _LAWS, Path("unused"), (), ["seed"])
    old = reader.fresh(module.entries[0], 60)
    assert old.runs, old.reason
    first = old.runs[0]
    assert first.inputs == {"sentence": '["seed"]'}
    weights = first.log_weights
    r = torch.tensor(weights["Loop.rule.spin:"], dtype=torch.float64)
    expected = weights["Loop.lex.0"] - torch.log1p(-r.exp())
    assert float(decode(first.value)) == pytest.approx(float(expected))
    assert compare_program(old, reader.repeated(old, 60))[0] == "agrees"


def test_static_arguments_can_change_while_host_data_stays_fixed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = loads("""object A : FinSet 1
object Out : Real 1
program witness[k : Nat](v : Real[Fin k]) : A -> Out
    let y = sum(v)
    return y
""").qiec
    assert module is not None
    entry = module.entries[0].with_(parameters=())

    def run(
        self: ProgramReader, entry: ProgramEntry, given: RunRecord, *, repeat: bool
    ) -> RunRecord:
        assert not given.inputs
        if given.statics["k"] != "2":
            return given.with_(failure="the result has two states")
        return given

    monkeypatch.setattr(ProgramReader, "run", run)
    record = ProgramReader(module, {}, Path("unused"), ()).fresh(entry, 60)
    assert record.runs and all(run.statics == {"k": "2"} for run in record.runs)


def test_old_scan_inputs_in_a_singleton_domain_use_its_only_position() -> None:
    """The old release read the tick as an Int in all three entries."""
    from quivers.dsl import parse
    from quivers.qiec.types import INT

    text = """object Tick : FinSet 1
object Total : Real 1
program cell(tick, prev) : Tick * Total -> Total
    let total = prev + 0.25
    return total
define run_all = scan(cell, init=t0)
program scanned() : Tick -> Total
    let t0 = 0.0
    let total <- apply run_all [t0]
    return total
"""
    module = loads(text).qiec
    assert module is not None
    entries = module.entries
    domains = read_programs.singleton_inputs(parse(text).statements, entries)
    assert set(domains) == {"cell", "cell.scan_step", "scanned"}
    for entry in entries:
        tick, *rest = entry.parameters
        assert domains[entry.name] == {tick.name}
        old = entry.with_(parameters=(tick.with_(type=INT), *rest))
        data = program_inputs(
            old, STYLES[0], entries=entries, singletons=domains[entry.name]
        )
        assert data[tick.name] == 0


def test_a_scan_uses_its_own_specialized_cell_table_extent() -> None:
    text = """object Input : FinSet 2
object Out : Real 1
program cell[n : Nat](t : Real[Fin n]) : Input -> Out
    let x = sum(t)
    return x
"""
    cell = _entry(text)
    bound = _entry(text.replace("[n : Nat]", "").replace("Fin n", "Fin 2"))
    called = bound.with_(name="cell__in_walk_final")
    assert scan_extents(cell, [cell, called]) == {"n": 2}
    other = _entry(text.replace("[n : Nat]", "").replace("Fin n", "Fin 3"))
    assert scan_extents(cell, [called, other.with_(name="cell__in_run_last")]) == {}


def test_replay_infers_an_additional_open_axis_from_the_same_data() -> None:
    text = """object Input : FinSet 2
object Out : Real 1
program totals[m : Nat, n : Nat](a : Real[Fin m], b : Real[Fin n]) : Input -> Out
    let s = sum(a) + sum(b)
    return s
"""
    module = loads(text).qiec
    assert module is not None
    reader = ProgramReader(module, _LAWS, Path("unused"), ())
    before = RunRecord(
        style="fixed first axis",
        seed=0,
        statics={"n": "2"},
        inputs={"a": "[1.0, 1.0, 1.0]", "b": "[1.0, 1.0]"},
    )
    after = reader.run(module.entries[0], before, repeat=True)
    assert not after.failure
    assert float(decode(after.value)) == 5


def test_named_parameters_recover_their_checked_tensor_shape() -> None:
    path = Path("docs/examples/qiec/shared-proof-encoder.qvr")
    module = loads(path.read_text()).qiec
    assert module is not None
    reader = ProgramReader(module, _LAWS, path, ["assess_encoded"], ["x", "y"])
    old = reader.fresh(module.entries[0], 60)
    assert old.runs, old.reason
    first = old.runs[0]
    assert first.inputs["sentence"] == '["x", "y"]'
    assert first.tensors["encoder.response"] == "[0.375, 0.625, 0.25, 0.8125]"
    assert compare_program(old, reader.repeated(old, 60))[0] == "agrees"


def test_deduction_input_uses_the_declared_lexicon() -> None:
    path = Path("docs/examples/qiec/packed-boolean-proof-outcomes.qvr")
    job = read_programs.Job(
        root=str(path.parent), files=(), repeat=False, output="", seconds=60, laws=_LAWS
    )
    record = read_programs.read_file(job, FileRecord(path=path.name))
    assert not record.reason
    fit = next(p for p in record.programs if p.name == "fit")
    assert fit.runs, fit.reason
    assert "x" in fit.runs[0].inputs["sentence"]


def test_index_maps_into_one_slice_can_use_the_zero_filling() -> None:
    entry = _entry("""object Item : FinSet 1
object Resp : FinSet 4
object Class : FinSet 2
object Value : Real 1
program p : Resp -> Value
    let probs : Class <- sample HalfNormal(scale=1.0)
    marginalize cls : Class <- Categorical(probs=probs) [over=Item]
        observe r : Resp <- Normal(loc=0.0, scale=1.0) [via=idx]
    return sum(probs)
""")
    assert program_inputs(entry, STYLES[0].with_(integers="zeros"))["idx"] == [0] * 4


def test_class_data_of_a_chain_use_positions_in_the_enclosing_program() -> None:
    child = _entry("""object Row : FinSet 4
object Out : Int
program p : Row -> Out
    observe y : Row <- Categorical(probs=[0.25, 0.75])
    let total = 1
    return total
""")
    # As in a scan, only the generated row entry records the observation.
    # The old release's enclosing entry has an Int vector as its datum.
    parent = _entry("""object Row : FinSet 4
object Out : Int
program p : Row -> Out
    observe y : Row <- Poisson(rate=1.0)
    let total = sum(y)
    return total
""").with_(sites=())
    assert program_inputs(parent, STYLES[0], entries=(child.with_(name="other.row"),))[
        "y"
    ] == [3, 1, 2, 5]
    assert program_inputs(parent, STYLES[0], entries=(child.with_(name="p.row"),))[
        "y"
    ] == [1, 0, 1, 0]


def test_a_program_of_a_sentence_alone_is_tried_on_four_words_at_most() -> None:
    header = "object N : FinSet 2\nobject Out : Real 1\n"
    only = _entry(
        header + "program p[n : Nat](w : String[Fin n]) : N -> Out\n    return 0.0\n"
    )
    beside = _entry(
        header + "program p[n : Nat](w : String[Fin n], x : Real) : N -> Out\n"
        "    return x\n"
    )
    assert {plan.extent for plan in program_plans(only)} == {1, 2, 3, 4}
    assert {plan.extent for plan in program_plans(beside)} == {1, 2, 3, 4, 5, 6}


def test_sentences_that_were_not_tried_are_counted() -> None:
    left_out = "no sentence of more than 4 words was tried"
    ran = RunRecord(style="interval, counts, 3", seed=0)
    before = FileRecord(
        path="a.qvr",
        programs=(
            ProgramRecord(name="short", runs=(ran,)),
            ProgramRecord(name="long", runs=(ran,), limited=left_out),
        ),
    )
    said = report(list(compare_file(before, before, None)))
    assert f"inputs left out: a.qvr long: {left_out}" in said
    assert "a.qvr short" not in said
    assert "longer ones were not: 1" in said


_FACTORED = """\
object Obs : FinSet 1
object Axis : FinSet 2
object Out : Real 1
program p(left : Real[Fin Axis, Fin Axis]) : Obs -> Out
    let q <- sample Normal(loc=1.0, scale=1.0)
    let l = cholesky((0.0 - q) * left)
    observe y : Obs <- Normal(loc=l[0, 0], scale=1.0)
    return q
export p
"""


def test_a_draw_made_to_find_the_sites_decides_no_density(tmp_path: Path) -> None:
    """The matrix is positive definite for a negative `q`, as the run's is."""
    file = tmp_path / "factored.qvr"
    file.write_text(_FACTORED)
    eye = torch.eye(2, dtype=torch.float64)
    bound = Model.from_file(file, entry="p").bind({"left": eye, "y": torch.zeros(1)})
    torch.manual_seed(0)
    with pytest.raises(SingularSystem):
        bound.trace({})
    for seed in range(3):
        torch.manual_seed(seed)
        run = torch.tensor(-2.0, dtype=torch.float64)
        assert reached_sites(bound, {"q": [run]})["q"].item() == -2.0
    with pytest.raises(SingularSystem):
        reached_sites(bound, {"q": [torch.tensor(2.0, dtype=torch.float64)]})


def test_partition_boundaries_start_at_zero_and_keep_event_times_in_range() -> None:
    entry = _entry("""object Out : Real 1
program survival[n:Nat,s:Nat,k:Nat](
    breaks:Real[Fin nat_add(s,1)],
    controls:Real[Fin s, Fin k],
    eta:Real[Fin n],
    t:Real[Fin n],
):n->Out
    observe t:n <- BernsteinHazard(breaks=breaks,controls=controls,log_rate=eta)
    return t
""")
    style = next(
        plan
        for plan in program_plans(entry)
        if plan.fillings.get("breaks") == "boundaries"
    )
    given = program_inputs(entry, style)
    assert given["breaks"] == [0.0, 1.0, 2.0, 3.0]
    assert given["t"] == [1 / 6, 1 / 3, 1 / 2]
    assert given["controls"] == [
        [1 / 6, 1 / 3, 1 / 2],
        [1 / 3, 1 / 2, 1 / 6],
        [1 / 2, 1 / 6, 1 / 3],
    ]
