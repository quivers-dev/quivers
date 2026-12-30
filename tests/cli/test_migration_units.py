"""Migration units: whole-unit rewrites, settling rounds, and the CLI."""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from pathlib import Path

import didactic.api as dx
import pytest

import quivers.cli.migrate as migrate_cli
import quivers.cli.migrations._unit as unit_module
from quivers.cli.migrations import compose_unit_migration
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as latest_hop
from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    _target_view,
    collect_edits,
    collect_unit_edits,
    migrate_unit_with,
    migrate_with,
    replace_span,
)
from quivers.dsl import qiec_lowering
from quivers.dsl.literate.tangle import read_module_text
from quivers.dsl.loading import CheckedFlatProgram
from quivers.dsl.modules.interpret import FlatProgram
from quivers.dsl.program_elaboration import CodomainRefusal
from tests.packages._support import package_manifest, write_package
from quivers.cli.migrations._unit import (
    FileContext,
    FileMigrationError,
    MigrationNote,
    MigrationUnit,
    UnitFile,
    UnitMigration,
)

REVISION = "v0.97.0"
RETURN = re.compile(rb"return (\d+)")


def _program(value: int) -> bytes:
    return f"define level() : Int !{{}} =\n    return {value}\n".encode()


def _levels(view: SchemaView) -> list[tuple[str, int]]:
    return [
        (vid, int(view.text(vid)))
        for vid in view.top_level_decls() + _descendants(view)
        if view.kind(vid) == "integer"
    ]


def _descendants(view: SchemaView) -> list[str]:
    found: list[str] = []
    stack = list(view.top_level_decls())
    while stack:
        vid = stack.pop()
        found.append(vid)
        stack.extend(view.outgoing_vids(vid))
    return found


def _unit_levels(context: FileContext) -> list[int]:
    return [
        int(match.group(1))
        for item in context.unit.files
        for match in RETURN.finditer(item.source)
    ]


def _raise_towards_the_largest(view: SchemaView, context: FileContext) -> list[Edit]:
    """Raise each returned integer by one while the unit returns a larger one."""
    largest = max(_unit_levels(context))
    return [
        replace_span(view, vid, str(value + 1))
        for vid, value in _levels(view)
        if value < largest
    ]


def _note_each_level(view: SchemaView, context: FileContext) -> list[Edit]:
    for vid, value in _levels(view):
        line = view.source[: view.span(vid)[0]].count(b"\n") + 1
        context.note(line, 12, f"returns {value}")
    return []


def _bound_by_largest_gap(view: SchemaView) -> int:
    return 8


RAISE = Feature(
    name="raise_levels",
    unit_collectors=(_raise_towards_the_largest, _note_each_level),
    site_bound=_bound_by_largest_gap,
)


def _migrate(files: Iterable[tuple[str, bytes]], *features: Feature) -> UnitMigration:
    return migrate_unit_with(
        features or (RAISE,),
        MigrationUnit.of(files),
        source_revision=REVISION,
        target_revision=REVISION,
    )


def test_unit_collectors_settle_round_by_round_on_the_whole_unit() -> None:
    result = _migrate((("a.qvr", _program(1)), ("b.qvr", _program(4))))
    assert result.files == (
        UnitFile(path="a.qvr", source=_program(4)),
        UnitFile(path="b.qvr", source=_program(4)),
    )
    assert result.notes == (
        MigrationNote(path="a.qvr", line=2, column=12, message="returns 4"),
        MigrationNote(path="b.qvr", line=2, column=12, message="returns 4"),
    )


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
def test_the_result_does_not_depend_on_the_order_of_the_unit(
    order: tuple[int, int, int],
) -> None:
    files = (("a.qvr", _program(1)), ("b.qvr", _program(6)), ("c.qvr", _program(3)))
    result = _migrate(files[index] for index in order)
    assert {item.path: item.source for item in result.files} == {
        "a.qvr": _program(6),
        "b.qvr": _program(6),
        "c.qvr": _program(6),
    }
    assert [item.path for item in result.files] == [files[i][0] for i in order]


def _toggle(view: SchemaView, context: FileContext) -> list[Edit]:
    del context
    return [replace_span(view, vid, str(1 - value)) for vid, value in _levels(view)]


def test_a_unit_that_does_not_settle_within_its_bound_is_refused_at_its_sites() -> None:
    toggle = Feature(
        name="toggle", unit_collectors=(_toggle,), site_bound=lambda view: 2
    )
    with pytest.raises(FileMigrationError) as raised:
        _migrate((("a.qvr", _program(0)), ("b.qvr", _program(1))), toggle)
    assert raised.value.path == "a.qvr"
    assert str(raised.value) == (
        "the hop's rewrites did not settle within 4 round(s), the number of "
        "sites its features can rewrite; still rewriting a.qvr:2:12 (toggle), "
        "b.qvr:2:12 (toggle)"
    )


def test_a_feature_that_rewrites_past_its_bound_is_refused_in_the_first_round() -> None:
    unbounded = Feature(
        name="unbounded",
        unit_collectors=(_raise_towards_the_largest,),
        site_bound=lambda view: 0,
    )
    with pytest.raises(FileMigrationError, match="within 0 round"):
        _migrate((("a.qvr", _program(1)), ("b.qvr", _program(2))), unbounded)


def _refuse_unequal_levels(view: SchemaView, context: FileContext) -> list[Edit]:
    """Refuse the file while the unit returns more than one level."""
    del view
    levels = set(_unit_levels(context))
    if len(levels) > 1:
        raise MigrationError(f"line 2, column 12: the unit returns {sorted(levels)}")
    return []


_REFUSE_UNEQUAL = Feature(
    name="refuse_unequal",
    unit_collectors=(_refuse_unequal_levels,),
    site_bound=lambda view: 0,
)


@pytest.mark.parametrize(
    "features", [(RAISE, _REFUSE_UNEQUAL), (_REFUSE_UNEQUAL, RAISE)]
)
def test_a_refusal_waits_for_the_edits_pending_in_its_round(
    features: tuple[Feature, ...],
) -> None:
    """A refusal of a state another feature is still rewriting is not final."""
    result = _migrate((("a.qvr", _program(1)), ("b.qvr", _program(3))), *features)
    assert [item.source for item in result.files] == [_program(3), _program(3)]


def test_a_refusal_in_a_settled_round_refuses_the_unit_at_its_file() -> None:
    with pytest.raises(FileMigrationError) as raised:
        _migrate((("a.qvr", _program(1)), ("b.qvr", _program(3))), _REFUSE_UNEQUAL)
    assert raised.value.path == "a.qvr"
    assert "line 2, column 12: the unit returns [1, 3]" in str(raised.value)


def _zero_unequal_levels(view: SchemaView, context: FileContext) -> list[Edit]:
    """Write 0 for each level while the unit returns more than one level."""
    if len(set(_unit_levels(context))) == 1:
        return []
    return [replace_span(view, vid, "0") for vid, _value in _levels(view)]


def _zeroing(*, reads_settled: bool) -> Feature:
    return Feature(
        name="zero_unequal",
        unit_collectors=(_zero_unequal_levels,),
        site_bound=lambda view: 1,
        reads_settled=reads_settled,
    )


@pytest.mark.parametrize("first", [True, False])
def test_a_feature_reading_settled_verdicts_waits_for_every_other_edit(
    first: bool,
) -> None:
    """The settled reader sees the unit only once the others have finished."""
    features = (_zeroing(reads_settled=True), RAISE)
    result = _migrate(
        (("a.qvr", _program(1)), ("b.qvr", _program(3))),
        *(features if first else features[::-1]),
    )
    assert [item.source for item in result.files] == [_program(3), _program(3)]


def test_a_settled_reader_edits_in_a_round_no_other_feature_edits() -> None:
    result = _migrate(
        (("a.qvr", _program(1)), ("b.qvr", _program(3))), _zeroing(reads_settled=True)
    )
    assert [item.source for item in result.files] == [_program(0), _program(0)]


def test_without_settled_reads_the_reader_edits_a_state_still_being_rewritten() -> None:
    """The control: the same reader, read in every round, overlaps the raise."""
    with pytest.raises(FileMigrationError, match="overlap"):
        _migrate(
            (("a.qvr", _program(1)), ("b.qvr", _program(3))),
            _zeroing(reads_settled=False),
            RAISE,
        )


def test_a_feature_that_reads_the_unit_must_bound_its_sites() -> None:
    with pytest.raises(dx.ValidationError, match="must bound the sites"):
        Feature(name="unbounded", unit_collectors=(_toggle,))


def _report_odd_levels(before: MigrationUnit, after: MigrationUnit) -> list[str]:
    assert [item.source for item in before.files] == [_program(1), _program(3)]
    return [
        f"{item.path}: returns {match.group(1).decode()}"
        for item in after.files
        for match in RETURN.finditer(item.source)
        if int(match.group(1)) % 2
    ]


def test_a_verifier_problem_refuses_the_unit_and_lists_every_site() -> None:
    checked = Feature(
        name="checked",
        unit_collectors=(_raise_towards_the_largest,),
        site_bound=_bound_by_largest_gap,
        verifiers=(_report_odd_levels,),
    )
    with pytest.raises(FileMigrationError) as raised:
        _migrate((("a.qvr", _program(1)), ("b.qvr", _program(3))), checked)
    assert str(raised.value) == (
        "the hop's rewrite leaves sites whose meaning changes: "
        "a.qvr: returns 3; b.qvr: returns 3"
    )


def test_a_file_that_does_not_parse_is_refused_by_its_path() -> None:
    with pytest.raises(FileMigrationError) as raised:
        _migrate((("a.qvr", _program(1)), ("b.qvr", b"define (\n")))
    assert raised.value.path == "b.qvr"
    assert "does not parse under v0.97.0" in str(raised.value)


def test_a_single_file_migrates_as_its_own_unit() -> None:
    assert migrate_with(
        (RAISE,), _program(2), source_revision=REVISION, target_revision=REVISION
    ) == _program(2)


def test_the_composed_chain_lifts_file_hops_over_a_unit() -> None:
    migrate = compose_unit_migration("v0.97.0", "HEAD")
    unit = MigrationUnit.of((("a.qvr", _program(1)), ("b.qvr", _program(2))))
    result = migrate(unit)
    assert (result.files, result.notes) == (unit.files, ())
    with pytest.raises(FileMigrationError) as raised:
        migrate(MigrationUnit.of((("a.qvr", _program(1)), ("b.qvr", b"define (\n"))))
    assert raised.value.path == "b.qvr"


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------


class _Recorder:
    """A unit migration that records its units, and refuses ``refuse``."""

    def __init__(self) -> None:
        self.units: list[tuple[str, ...]] = []
        self.roots: list[tuple[str, ...]] = []

    def __call__(self, unit: MigrationUnit) -> UnitMigration:
        self.units.append(tuple(Path(item.path).name for item in unit.files))
        self.roots.append(unit.roots)
        files: list[UnitFile] = []
        for item in unit.files:
            if b"refuse" in item.source:
                raise FileMigrationError(item.path, "line 1, column 1: refused")
            files.append(
                UnitFile(path=item.path, source=item.source.replace(b"old", b"new"))
            )
        notes = tuple(
            MigrationNote(path=item.path, line=1, column=1, message="review")
            for item in unit.files
            if b"note" in item.source
        )
        return UnitMigration(files=tuple(files), notes=notes)


def _args(*paths: Path) -> argparse.Namespace:
    return argparse.Namespace(
        check=False,
        roots=None,
        from_ref="v0.97.0",
        to_ref=["HEAD"],
        output=None,
        dry_run=False,
        paths=[str(path) for path in paths],
    )


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    recording = _Recorder()
    monkeypatch.setattr(
        migrate_cli, "compose_checked_migration", lambda source, target: recording
    )
    return recording


def test_a_refusal_in_one_unit_writes_no_file_of_any_unit(
    tmp_path: Path, recorder: _Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "a.qvr").write_bytes(b"old\n")
    (second / "b.qvr").write_bytes(b"old\n")
    (second / "c.qvr").write_bytes(b"refuse\n")
    assert migrate_cli.main(_args(first, second)) == 2
    assert (first / "a.qvr").read_bytes() == b"old\n"
    assert (second / "b.qvr").read_bytes() == b"old\n"
    assert capsys.readouterr().err == (
        f"qvr migrate: {second / 'c.qvr'}: line 1, column 1: refused\n"
    )


def test_units_are_directory_arguments_named_files_and_markdown_blocks(
    tmp_path: Path, recorder: _Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "a.qvr").write_bytes(b"old\n")
    (first / "b.qvr").write_bytes(b"old note\n")
    (second / "c.qvr").write_bytes(b"old\n")
    (tmp_path / "d.qvr").write_bytes(b"old\n")
    (tmp_path / "e.qvr").write_bytes(b"old\n")
    guide = tmp_path / "guide.md"
    guide.write_text("```qvr\nold\n```\n\n```qvr\nold\n```\n")
    assert (
        migrate_cli.main(
            _args(first, second, tmp_path / "d.qvr", tmp_path / "e.qvr", guide)
        )
        == 0
    )
    assert sorted(recorder.units) == sorted(
        [
            ("a.qvr", "b.qvr"),
            ("c.qvr",),
            ("d.qvr", "e.qvr"),
            ("guide.md#block",),
            ("guide.md#block",),
        ]
    )
    for path in (first / "a.qvr", second / "c.qvr", tmp_path / "d.qvr"):
        assert path.read_bytes() == b"new\n"
    assert guide.read_text() == "```qvr\nnew\n```\n\n```qvr\nnew\n```\n"
    assert f"{first / 'b.qvr'}:1:1: note: review" in capsys.readouterr().out


def test_each_root_argument_is_an_import_root_of_every_unit(
    tmp_path: Path, recorder: _Recorder
) -> None:
    models = tmp_path / "models"
    models.mkdir()
    (models / "a.qvr").write_bytes(b"old\n")
    guide = tmp_path / "guide.md"
    guide.write_text("```qvr\nold\n```\n")
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    args = _args(models, guide)
    args.roots = [str(fixtures), str(tmp_path / "shared")]
    assert migrate_cli.main(args) == 0
    expected = (str(fixtures.resolve()), str((tmp_path / "shared").resolve()))
    assert recorder.roots == [expected, expected]


def test_the_file_blocks_of_a_page_form_one_unit_below_the_page(
    tmp_path: Path, recorder: _Recorder
) -> None:
    guide = tmp_path / "guide.md"
    guide.write_text(
        "<!-- compile: file sigs.qvr -->\n```qvr\nold\n```\n\n"
        "<!-- compile: file worlds/main.qvr -->\n```qvr\nold\n```\n\n"
        "```qvr\nold\n```\n"
    )
    assert migrate_cli.main(_args(guide)) == 0
    assert sorted(recorder.units) == [("guide.md#block",), ("sigs.qvr", "main.qvr")]
    package = recorder.units.index(("sigs.qvr", "main.qvr"))
    assert recorder.roots[package] == (f"{guide}#files",)
    assert guide.read_text().count("```qvr\nnew\n```") == 3


def test_the_modules_of_one_workspace_form_one_unit(
    tmp_path: Path, recorder: _Recorder
) -> None:
    package = write_package(
        tmp_path / "workspace",
        package_manifest("shapes", "0.1.0", modules=("shapes.left.a",)),
        {"shapes.left.a": "old\n", "shapes.right.b": "old\n"},
    )
    loose = tmp_path / "loose"
    loose.mkdir()
    (loose / "c.qvr").write_bytes(b"old\n")
    arguments = (package / "shapes" / "left", package / "shapes" / "right", loose)
    assert migrate_cli.main(_args(*arguments)) == 0
    assert sorted(recorder.units) == [("a.qvr", "b.qvr"), ("c.qvr",)]


_OBSERVED = {
    "flatten": """define flat(x : Real[Fin 2, Fin 3]) : Real[Fin 6] !{} =
    return flatten(x)
""",
    "concat": """define joined(x : Real[Fin 2], y : Real[Fin 3]) : Real[Fin 5] !{} =
    return concat(x, y)
""",
    "codomain": """object Obs : Real 1

program count(n : Int) : Obs -> Obs
    let m = n + 1
    return m
""",
    "class-draw": """object In : Real 2
object Out : FinSet 4

morphism kernel : In -> Out ~ Categorical

program prog(k : Int) : In -> Out
    let x <- sample kernel
    let y = x + k
    return x
""",
}
"""Sources the hop rewrites by what the compiler observes at one site."""


@pytest.mark.parametrize(
    "source",
    [
        *(pytest.param(text, id=name) for name, text in _OBSERVED.items()),
        *(
            pytest.param(
                example.source.decode("utf-8"), id=f"{feature.name}-{example.name}"
            )
            for feature in latest_hop.FEATURES
            for example in feature.rewrites
        ),
    ],
)
def test_a_module_of_a_package_migrates_as_the_same_loose_file(
    tmp_path: Path, source: str
) -> None:
    """What the compiler observes of a package's module is placed in its file.

    Mutation caught: labelling a unit's package modules with anything but
    their files' paths, which drops each observation, so that a rewrite read
    from the checked program leaves the module as it was.
    """
    package = write_package(
        tmp_path / "package",
        package_manifest("held", "0.1.0", modules=("held.lib",)),
        {"held.lib": source},
    )
    loose = tmp_path / "loose" / "lib.qvr"
    loose.parent.mkdir()
    loose.write_text(source, encoding="utf-8")

    def migrated(path: Path) -> tuple[bytes | str, list[tuple[int, int, str]]]:
        try:
            result = migrate_unit_with(
                latest_hop.FEATURES,
                MigrationUnit.of(((str(path), path.read_bytes()),)),
                source_revision=REVISION,
                target_revision="HEAD",
            )
        except MigrationError as error:
            return str(error).replace(str(path), "lib.qvr"), []
        notes = [(note.line, note.column, note.message) for note in result.notes]
        return result.files[0].source, notes

    written = migrated(loose)
    assert written[0] != source.encode("utf-8")
    assert migrated(package / "held" / "lib.qvr") == written


def test_a_loose_file_resolves_its_imports_from_the_unit_roots(tmp_path: Path) -> None:
    """A file imports a sibling by a path taken from a root above both."""
    root = tmp_path / "modules"
    (root / "pkg").mkdir(parents=True)
    used = root / "pkg" / "base.qvr"
    user = root / "pkg" / "user.qvr"
    used.write_text("export define one() : Real !{} =\n    return 1.0\n")
    user.write_text(
        "import pkg.base as B\n\ndefine two() : Real !{} =\n    return B.one() + 1.0\n"
    )
    files = tuple((str(path), path.read_bytes()) for path in (used, user))
    with pytest.raises(MigrationError, match="no module pkg.base"):
        MigrationUnit.of(files).graph(str(user))
    rooted = MigrationUnit.of(files, roots=(str(root),))
    assert rooted.graph(str(user)) is not None
    assert rooted.with_sources(files).roots == (str(root),)


def test_a_file_named_by_no_module_path_is_read_as_a_root(tmp_path: Path) -> None:
    """A hyphenated file is a root no module imports, and it still resolves."""
    path = tmp_path / "lexical-uncertainty.qvr"
    source = b"define one() : Real !{} =\n    return 1.0\n"
    path.write_bytes(source)
    unit = MigrationUnit.of(((str(path), source),))
    assert unit.graph(str(path)) is not None


# ---------------------------------------------------------------------------
# Dependency order across the units of one run
# ---------------------------------------------------------------------------


class _Reader:
    """A unit migration that loads the files its sources name.

    A line ``uses PATH`` names a file, relative to the source's directory,
    that the source imports; the migration reads it as the compiler loads a
    module, and refuses when it reads ``old`` there. Every unit it is asked
    to migrate is recorded, in order.
    """

    def __init__(self) -> None:
        self.attempts: list[tuple[str, ...]] = []

    def __call__(self, unit: MigrationUnit) -> UnitMigration:
        self.attempts.append(tuple(Path(item.path).name for item in unit.files))
        files: list[UnitFile] = []
        for item in unit.files:
            for line in item.source.decode("utf-8").splitlines():
                if line.startswith("uses "):
                    used = Path(item.path).parent / line.removeprefix("uses ")
                    if read_module_text(used).startswith("old"):
                        raise FileMigrationError(
                            item.path, f"line 1, column 1: reads unmigrated {used.name}"
                        )
            files.append(
                UnitFile(path=item.path, source=item.source.replace(b"old", b"new"))
            )
        return UnitMigration(files=tuple(files))


@pytest.fixture
def reader(monkeypatch: pytest.MonkeyPatch) -> _Reader:
    reading = _Reader()
    monkeypatch.setattr(
        migrate_cli, "compose_checked_migration", lambda source, target: reading
    )
    return reading


def _chain(root: Path) -> tuple[Path, Path, Path]:
    """Three units, each importing the one below it."""
    for name in ("top", "mid", "base"):
        (root / name).mkdir()
    top = root / "top" / "top.qvr"
    mid = root / "mid" / "mid.qvr"
    base = root / "base" / "base.qvr"
    top.write_bytes(b"old top\nuses ../mid/mid.qvr\n")
    mid.write_bytes(b"old mid\nuses ../base/base.qvr\n")
    base.write_bytes(b"old base\n")
    return top, mid, base


def test_a_unit_is_checked_after_the_units_it_reads(
    tmp_path: Path, reader: _Reader
) -> None:
    """The importers come first on the command line; their imports migrate first."""
    top, mid, base = _chain(tmp_path)
    assert migrate_cli.main(_args(top.parent, mid.parent, base.parent)) == 0
    assert top.read_bytes() == b"new top\nuses ../mid/mid.qvr\n"
    assert mid.read_bytes() == b"new mid\nuses ../base/base.qvr\n"
    assert base.read_bytes() == b"new base\n"
    assert reader.attempts == [
        ("top.qvr",),
        ("mid.qvr",),
        ("base.qvr",),
        ("mid.qvr",),
        ("top.qvr",),
    ]


def test_units_already_in_dependency_order_migrate_once_each(
    tmp_path: Path, reader: _Reader
) -> None:
    top, mid, base = _chain(tmp_path)
    assert migrate_cli.main(_args(base.parent, mid.parent, top.parent)) == 0
    assert reader.attempts == [("base.qvr",), ("mid.qvr",), ("top.qvr",)]


def test_a_dry_run_checks_against_migrated_text_and_writes_nothing(
    tmp_path: Path, reader: _Reader, capsys: pytest.CaptureFixture[str]
) -> None:
    top, mid, base = _chain(tmp_path)
    args = _args(top.parent, mid.parent, base.parent)
    args.dry_run = True
    assert migrate_cli.main(args) == 0
    assert base.read_bytes() == b"old base\n"
    assert read_module_text(base) == "old base\n"
    out = capsys.readouterr().out
    assert all(f"would migrate {path}" in out for path in (top, mid, base))


def test_a_file_outside_the_run_is_read_from_disk(
    tmp_path: Path, reader: _Reader, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only the run's own units stand in for files; an unmigrated import refuses."""
    top, mid, _ = _chain(tmp_path)
    assert migrate_cli.main(_args(top.parent, mid.parent)) == 2
    assert capsys.readouterr().err == (
        f"qvr migrate: {mid}: line 1, column 1: reads unmigrated base.qvr\n"
    )
    assert top.read_bytes() == b"old top\nuses ../mid/mid.qvr\n"


def test_two_units_that_read_each_other_are_refused(
    tmp_path: Path, reader: _Reader, capsys: pytest.CaptureFixture[str]
) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    left.mkdir()
    right.mkdir()
    (left / "a.qvr").write_bytes(b"old a\nuses ../right/c.qvr\n")
    (left / "b.qvr").write_bytes(b"old b\n")
    (right / "c.qvr").write_bytes(b"old c\n")
    (right / "d.qvr").write_bytes(b"old d\nuses ../left/b.qvr\n")
    assert migrate_cli.main(_args(left, right)) == 2
    back = (left / "b.qvr").resolve()
    assert capsys.readouterr().err == (
        f"qvr migrate: {back}: its unit reads {(right / 'c.qvr').resolve()}, and "
        f"that unit's migration reads {back} back; migrate the files that import "
        "each other in one unit, below one directory argument\n"
    )
    assert (left / "a.qvr").read_bytes() == b"old a\nuses ../right/c.qvr\n"


_DURATIONS = """\
# Durations

```qvr
export family Duration : Type
    constructor Between : Real * Real -> Duration

export define width(d : Duration) : Real !{} =
    case d
        Between(low, high) =>
            return high - low
```
"""

_WIDTHS = """\
# Widths

```qvr
import dur as T

export define widths[n : Nat](lo : Real[Fin n]) : Real[Fin n] !{} =
    let d <- T.width(T.Between(1.0, 2.0))
    return for i : Fin n. lo[i] + d
```
"""

_SPANS = """\
# Spans

```qvr
import dur as B

export family Span : Type
    constructor Span : B.Duration * Real -> Span

export define length(s : Span) : Real !{} =
    case s
        Span(d, scale) =>
            let w <- B.width(d)
            return scale * w
```
"""

_LENGTHS = """\
# Lengths

```qvr
import dur as B
import span as S

export define lengths[n : Nat](lo : Real[Fin n]) : Real[Fin n] !{} =
    let s <- S.length(S.Span(B.Between(1.0, 2.0), 3.0))
    return for i : Fin n. lo[i] + s
```
"""


def test_an_importer_reads_its_siblings_migrated_constructor(tmp_path: Path) -> None:
    """The importer's tabulation is checked against `Real, Real`, two fields.

    Checked against the sibling on disk, `Real * Real` is one product field
    and the sibling's own two-field branch does not check.
    """
    durations = tmp_path / "dur.qvr.md"
    widths = tmp_path / "use.qvr.md"
    durations.write_text(_DURATIONS)
    widths.write_text(_WIDTHS)
    args = _args(widths, durations)
    assert migrate_cli.main(args) == 0
    assert durations.read_text() == _DURATIONS.replace("Real * Real", "Real, Real")
    assert widths.read_text() == _WIDTHS


def test_a_three_level_chain_migrates_in_one_run(tmp_path: Path) -> None:
    """Each level's check reads the levels below it, migrated."""
    paths = {
        "dur": (tmp_path / "dur.qvr.md", _DURATIONS),
        "span": (tmp_path / "span.qvr.md", _SPANS),
        "top": (tmp_path / "top.qvr.md", _LENGTHS),
    }
    for path, text in paths.values():
        path.write_text(text)
    assert (
        migrate_cli.main(_args(*(paths[name][0] for name in ("top", "span", "dur"))))
        == 0
    )
    assert paths["dur"][0].read_text() == _DURATIONS.replace(
        "Real * Real", "Real, Real"
    )
    assert paths["span"][0].read_text() == _SPANS.replace(
        "B.Duration * Real", "B.Duration, Real"
    )
    assert paths["top"][0].read_text() == _LENGTHS


def test_no_file_is_checked_over_an_unmigrated_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file listed first is set aside before any check, then checked once.

    Its import is written at the target and is checked once, when it is
    finished. No hop changes the file after the first, and each later one
    reads the same check. A check of the file made over the released reading
    would be a second.
    """
    checked: list[str] = []
    check = unit_module.check_past_codomains

    def recorded(
        flat: FlatProgram,
        refusals: list[CodomainRefusal],
        *,
        module_name: str,
        file_path: str,
    ) -> CheckedFlatProgram:
        """Record a check and make it.

        Parameters
        ----------
        flat : FlatProgram
            The program.
        refusals : list[CodomainRefusal]
            Filled with its codomain refusals.
        module_name : str
            Its module's name.
        file_path : str
            Its root file.

        Returns
        -------
        CheckedFlatProgram
            The check's result.
        """
        checked.append(Path(file_path.split("#", 1)[0]).name)
        return check(flat, refusals, module_name=module_name, file_path=file_path)

    monkeypatch.setattr(unit_module, "check_past_codomains", recorded)
    durations = tmp_path / "dur.qvr.md"
    durations.write_text(_DURATIONS.replace("Real * Real", "Real, Real"))
    widths = tmp_path / "use.qvr.md"
    widths.write_text(_WIDTHS)
    assert migrate_cli.main(_args(widths, durations)) == 0
    assert checked == ["dur.qvr.md", "use.qvr.md"]


_SITES = """\
family Mark : Type deriving (Eq)
    constructor Dot : Mark
    constructor Box : Int -> Mark

export define outer[m : Nat, n : Nat](x : Real[Fin m], y : Real[Fin n]) : Real[Fin m, Fin n] !{} =
    return for i : Fin m, j : Fin n. x[i] * y[j]
"""


def test_a_checked_file_is_interpreted_and_prepared_once_for_its_sites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sites read of a checked file are those read of an unchecked one."""
    fresh = MigrationUnit.of((("m.qvr", _SITES.encode()),))
    expected = fresh.tensor_sites("m.qvr")
    assert expected
    alone = MigrationUnit.of((("m.qvr", _SITES.encode()),)).checked("m.qvr")
    assert alone.failure is None
    assert alone.tabulations

    unit = MigrationUnit.of((("m.qvr", _SITES.encode()),))
    assert unit.checked("m.qvr") == alone

    def refused(*_args: object, **_kwargs: object) -> object:
        """Fail: the program was interpreted or prepared again.

        Parameters
        ----------
        *_args : object
            Ignored.
        **_kwargs : object
            Ignored.

        Returns
        -------
        object
            Never returns.

        Raises
        ------
        AssertionError
            Always.
        """
        raise AssertionError("the program was interpreted or prepared again")

    monkeypatch.setattr(unit_module, "interpret", refused)
    monkeypatch.setattr(qiec_lowering, "prepared_source", refused)
    assert unit.tensor_sites("m.qvr") == expected


def test_a_file_whose_sites_are_read_first_is_checked_with_every_observation() -> None:
    alone = MigrationUnit.of((("m.qvr", _SITES.encode()),)).checked("m.qvr")
    unit = MigrationUnit.of((("m.qvr", _SITES.encode()),))
    unit.tensor_sites("m.qvr")
    assert unit.checked("m.qvr") == alone


def test_a_literate_module_resolves_its_imports_in_its_package(tmp_path: Path) -> None:
    """A block of a package's literate module imports a sibling by package path.

    The block is a root read in the package's build, and its sibling is
    read migrated, so the package migrates in one command.
    """
    package = write_package(
        tmp_path / "spans",
        package_manifest("spans", "0.1.0", modules=("spans.dur", "spans.use")),
        {},
    )
    (package / "spans").mkdir()
    durations = package / "spans" / "dur.qvr.md"
    widths = package / "spans" / "use.qvr.md"
    durations.write_text(_DURATIONS)
    importer = _WIDTHS.replace("import dur as T", "import spans.dur as T")
    widths.write_text(importer)
    assert migrate_cli.main(_args(package)) == 0
    assert durations.read_text() == _DURATIONS.replace("Real * Real", "Real, Real")
    assert widths.read_text() == importer


def test_a_package_that_does_not_resolve_migrates_below_its_import_roots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without roots a package file is read in its build; with roots, loosely."""
    package = write_package(
        tmp_path / "spans",
        package_manifest(
            "spans",
            "0.1.0",
            'absent = { path = "../absent" }',
            modules=("spans.dur", "spans.use"),
        ),
        {},
    )
    (package / "spans").mkdir()
    durations = package / "spans" / "dur.qvr.md"
    widths = package / "spans" / "use.qvr.md"
    durations.write_text(_DURATIONS)
    importer = _WIDTHS.replace("import dur as T", "import spans.dur as T")
    widths.write_text(importer)
    assert migrate_cli.main(_args(package)) == 2
    assert "the source does not resolve" in capsys.readouterr().err
    assert durations.read_text() == _DURATIONS
    rooted = _args(package)
    rooted.roots = [str(package)]
    assert migrate_cli.main(rooted) == 0
    assert durations.read_text() == _DURATIONS.replace("Real * Real", "Real, Real")
    assert widths.read_text() == importer


# ---------------------------------------------------------------------------
# Files already at the target surface
# ---------------------------------------------------------------------------

_RELEASED_ARITY = b"family Pair : Type\n    constructor Both : Real * Real -> Pair\n"
_TARGET_ARITY = b"family Pair : Type\n    constructor Both : Real, Real -> Pair\n"


def test_a_file_already_at_the_target_is_left_and_noted() -> None:
    migrate = compose_unit_migration("v0.97.0", "HEAD")
    result = migrate(
        MigrationUnit.of((("old.qvr", _RELEASED_ARITY), ("new.qvr", _TARGET_ARITY)))
    )
    assert [item.source for item in result.files] == [_TARGET_ARITY, _TARGET_ARITY]
    assert [note.format() for note in result.notes] == [
        "new.qvr:1:1: note: not rewritten: the source parses at HEAD and not "
        "at v0.97.0, so it is left as written"
    ]


def test_a_unit_of_settled_files_is_returned_as_written() -> None:
    migrate = compose_unit_migration("v0.97.0", "HEAD")
    result = migrate(MigrationUnit.of((("new.qvr", _TARGET_ARITY),)))
    assert result.files == (UnitFile(path="new.qvr", source=_TARGET_ARITY),)


def test_a_settled_file_is_read_as_context_by_the_files_that_migrate(
    tmp_path: Path,
) -> None:
    """The importer's check reads its sibling at the target, from the unit."""
    used = tmp_path / "dur.qvr"
    user = tmp_path / "use.qvr"
    settled = (
        _DURATIONS.split("```qvr\n")[1]
        .split("```")[0]
        .replace("Real * Real", "Real, Real")
    )
    importer = _WIDTHS.split("```qvr\n")[1].split("```")[0]
    used.write_text(_DURATIONS.split("```qvr\n")[1].split("```")[0])
    user.write_text(importer)
    migrate = compose_unit_migration("v0.97.0", "HEAD")
    result = migrate(
        MigrationUnit.of(
            ((str(used), settled.encode()), (str(user), importer.encode()))
        )
    )
    assert [item.source.decode() for item in result.files] == [settled, importer]


def test_a_file_that_parses_at_neither_revision_is_refused_with_both_failures() -> None:
    mixed = _TARGET_ARITY + (
        b"\ntheory Pointed\n    sorts W\n    operations\n        zero : -> W\n"
    )
    migrate = compose_unit_migration("v0.97.0", "HEAD")
    with pytest.raises(FileMigrationError) as raised:
        migrate(MigrationUnit.of((("mixed.qvr", mixed),)))
    assert raised.value.path == "mixed.qvr"
    message = str(raised.value)
    assert message.startswith("source does not parse under v0.97.0: ")
    assert "; and source does not parse under HEAD: " in message


# ---------------------------------------------------------------------------
# Dependencies outside the run, migrated in memory
# ---------------------------------------------------------------------------


def _literate_package(
    directory: Path,
    name: str,
    module: str,
    text: str,
    dependencies: str = "",
    language: str | None = "v0.97.0",
) -> Path:
    package = write_package(
        directory,
        package_manifest(
            name,
            "0.1.0",
            dependencies,
            modules=(f"{name}.{module}",),
            language=language,
        ),
        {},
    )
    (package / name).mkdir()
    path = package / name / f"{module}.qvr.md"
    path.write_text(text)
    return path


def test_a_dependency_outside_the_run_is_read_migrated_and_never_written(
    tmp_path: Path,
) -> None:
    """The consumer is checked against `Real, Real`; the dependency stays as published."""
    durations = _literate_package(tmp_path / "dep", "dep", "dur", _DURATIONS)
    importer = _WIDTHS.replace("import dur as T", "import dep.dur as T")
    widths = _literate_package(
        tmp_path / "app", "app", "use", importer, 'dep = { path = "../dep" }'
    )
    assert migrate_cli.main(_args(tmp_path / "app")) == 0
    assert durations.read_text() == _DURATIONS
    assert widths.read_text() == importer


def test_a_dependency_that_names_the_running_surface_is_read_as_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Text of v0.97.0 there has one field, and its reader's two do not match."""
    durations = _literate_package(
        tmp_path / "dep", "dep", "dur", _DURATIONS, language=None
    )
    importer = _WIDTHS.replace("import dur as T", "import dep.dur as T")
    widths = _literate_package(
        tmp_path / "app", "app", "use", importer, 'dep = { path = "../dep" }'
    )
    assert migrate_cli.main(_args(tmp_path / "app")) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"qvr migrate: {widths}: cumulative block at line 3: line ")
    assert f"{durations.resolve()}:9:8: [qiec-coverage]" in err
    assert "binds 2 fields; expected 1" in err
    assert durations.read_text() == _DURATIONS
    assert widths.read_text() == importer


def test_dependencies_of_dependencies_migrate_in_memory_first(tmp_path: Path) -> None:
    durations = _literate_package(tmp_path / "base", "base", "dur", _DURATIONS)
    spans_text = _SPANS.replace("import dur as B", "import base.dur as B")
    spans = _literate_package(
        tmp_path / "mid", "mid", "span", spans_text, 'base = { path = "../base" }'
    )
    lengths = _LENGTHS.replace("import dur as B", "import base.dur as B").replace(
        "import span as S", "import mid.span as S"
    )
    top = _literate_package(
        tmp_path / "top",
        "top",
        "lengths",
        lengths,
        'base = { path = "../base" }\nmid = { path = "../mid" }',
    )
    assert migrate_cli.main(_args(tmp_path / "top")) == 0
    assert durations.read_text() == _DURATIONS
    assert spans.read_text() == spans_text
    assert top.read_text() == lengths


def test_a_dependency_that_does_not_migrate_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The dependency's own tabulation needs its checked layout, which it lacks."""
    broken = _DURATIONS.replace(
        "```\n",
        "\nexport define shifted[n : Nat](lo : Real[Fin n]) : Real[Fin n] !{} =\n"
        "    return for i : Fin n. lo[i] + missing\n```\n",
    )
    durations = _literate_package(tmp_path / "dep", "dep", "dur", broken)
    importer = _WIDTHS.replace("import dur as T", "import dep.dur as T")
    widths = _literate_package(
        tmp_path / "app", "app", "use", importer, 'dep = { path = "../dep" }'
    )
    assert migrate_cli.main(_args(tmp_path / "app")) == 2
    err = capsys.readouterr().err
    located = durations.resolve()
    assert err == (
        f"qvr migrate: {located}: a module a file of the run imports, migrated in "
        "memory and never written, does not migrate: cumulative block at line 3: "
        "line 10, column 12: the hop reads the layout of each tabulation from the "
        "checked program, and the program does not check: "
        f"{located}#block:10:34: [qiec-unbound] unbound local 'missing'\n"
    )
    assert durations.read_text() == broken
    assert widths.read_text() == importer


# ---------------------------------------------------------------------------
# Every compiler refusal is a refusal of the migration
# ---------------------------------------------------------------------------


def test_a_notation_that_does_not_resolve_refuses_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The notation scope is read while the program is interpreted."""
    source = "object X : FinSet 2\nopen notation Missing\n"
    path = tmp_path / "scoped.qvr"
    path.write_text(source)
    assert migrate_cli.main(_args(path)) == 2
    assert capsys.readouterr().err == (
        f"qvr migrate: {path}: {path}: the hop reads what the source's types denote, and "
        f"the source does not resolve: {path}:2:0: [qiec-notation] `Missing` "
        "names no notation and no imported module\n"
    )
    assert path.read_text() == source


def test_a_step_the_checker_refuses_is_a_program_that_does_not_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A step no release checks is left as written, and the refusal is reported."""
    source = (
        "object Obs : Real 1\n"
        "morphism prior : Obs -> Obs [role=kernel] ~ Normal\n"
        "morphism likelihood : Obs -> Obs [role=kernel] ~ Normal\n"
        "define chain = prior >> likelihood\n"
        "program prog : Obs -> Obs\n    let x <- apply chain [q]\n    return x\n"
        "export prog\n"
    )
    path = tmp_path / "steps.qvr"
    path.write_text(source)
    assert migrate_cli.main(_args(path)) == 1
    assert path.read_text() == source
    report = capsys.readouterr().err
    assert "'chain' runs no scan" in report
    assert "refuses 1 of 1 file(s)" in report


def _qvr_block(page: str) -> str:
    """The QVR source of a one-block Markdown fixture."""
    return page.split("```qvr\n", 1)[1].split("```", 1)[0]


def test_a_root_that_is_also_the_directory_argument_is_one_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--root DIR DIR`, spelled relatively and absolutely, reads each module once.

    The literate module is read from disk below the import directories.
    """
    (tmp_path / "dur.qvr.md").write_text(_DURATIONS)
    (tmp_path / "use.qvr").write_text(_qvr_block(_WIDTHS))
    monkeypatch.chdir(tmp_path)
    args = _args(Path("."))
    args.roots = [str(tmp_path)]
    assert migrate_cli.main(args) == 0
    assert (tmp_path / "use.qvr").read_text() == _qvr_block(_WIDTHS)


_CLASS_DRAWS = """\
object Label : FinSet 3
object Row : Real 1

program p(w : Real[Fin 3]) : Row -> Row
    let k : Label <- sample Categorical(probs=[0.2, 0.3, 0.5])
    let m = w[k]
    observe y <- Normal(loc=m, scale=1.0)
    return y

export p
"""


def _fail_on(monkeypatch: pytest.MonkeyPatch, name: str, error: Exception) -> list[str]:
    """Make the target compiler's check fail on the files of one name.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores the check.
    name : str
        The file name.
    error : Exception
        What the check raises, after it has checked the file.

    Returns
    -------
    list[str]
        The files checked, as they are checked.
    """
    check = unit_module.check_past_codomains
    seen: list[str] = []

    def failing(
        flat: FlatProgram,
        refusals: list[CodomainRefusal],
        *,
        module_name: str,
        file_path: str,
    ) -> CheckedFlatProgram:
        """The check, failing on the named files once it has read them."""
        seen.append(Path(file_path).name)
        found = check(flat, refusals, module_name=module_name, file_path=file_path)
        if Path(file_path).name == name:
            raise error
        return found

    monkeypatch.setattr(unit_module, "check_past_codomains", failing)
    return seen


def _unit_features() -> tuple[Feature, ...]:
    """The latest hop's features that read the unit."""
    return tuple(item for item in latest_hop.FEATURES if item.unit_collectors)


@pytest.mark.parametrize("feature", _unit_features(), ids=lambda item: item.name)
def test_no_unit_collector_lets_a_compiler_fault_through(
    feature: Feature, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every row reading the check returns edits or refuses; none crashes."""
    _fail_on(monkeypatch, "a.qvr", ValueError("a broken invariant"))
    source = _CLASS_DRAWS.encode()
    unit = MigrationUnit.of((("a.qvr", source),))
    context = FileContext(unit=unit, path="a.qvr", notes=[])
    _edits, refusals = collect_unit_edits(
        (feature,), _target_view(source, latest_hop.TARGET_REVISION), context
    )
    for refusal in refusals:
        assert "ValueError: a broken invariant" in str(refusal)


def test_a_compiler_fault_refuses_its_file_and_the_run_reads_the_others(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The fault is reported once, at its file, and nothing is written."""
    for directory in ("one", "two"):
        (tmp_path / directory).mkdir()
        for name in ("bad.qvr", "good.qvr"):
            (tmp_path / directory / name).write_text(_CLASS_DRAWS)
    seen = _fail_on(monkeypatch, "bad.qvr", ValueError("a broken invariant"))
    args = _args(tmp_path / "one", tmp_path / "two")
    assert migrate_cli.main(args) == 2
    reported = capsys.readouterr().err.splitlines()
    assert len(reported) == 2
    for directory, line in zip(("one", "two"), reported, strict=True):
        assert str(tmp_path / directory / "bad.qvr") in line
        assert re.search(r"after line \d+: the target compiler fails", line)
        assert line.endswith("ValueError: a broken invariant")
    assert seen.count("good.qvr") >= 2
    assert (tmp_path / "one" / "good.qvr").read_text() == _CLASS_DRAWS


def test_a_failing_check_runs_once_for_every_row_reading_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fault is kept as any other result of the check is."""
    seen = _fail_on(monkeypatch, "a.qvr", ValueError("a broken invariant"))
    unit = MigrationUnit.of((("a.qvr", _CLASS_DRAWS.encode()),))
    for _ in range(3):
        with pytest.raises(FileMigrationError, match="a broken invariant") as raised:
            unit.checked("a.qvr")
        assert raised.value.path == "a.qvr"
    assert seen == ["a.qvr"]


def test_a_failing_collector_refuses_the_file_at_its_construct() -> None:
    """A syntactic or a unit collector's own failure is a refusal."""

    def on_vertex(view: SchemaView, vid: str) -> list[Edit]:
        """Fail on every program."""
        raise KeyError("lost")

    def on_file(view: SchemaView) -> list[Edit]:
        """Fail on every file."""
        raise KeyError("lost")

    def on_unit(view: SchemaView, context: FileContext) -> list[Edit]:
        """Fail on every file of a unit."""
        raise KeyError("lost")

    schema = _target_view(_CLASS_DRAWS.encode(), latest_hop.TARGET_REVISION)
    vertex = Feature(name="v", vertex_collectors={"program_decl": on_vertex})
    with pytest.raises(MigrationError, match=r"line 4, column 1: feature 'v' .*lost"):
        collect_edits((vertex,), schema)
    with pytest.raises(MigrationError, match=r"feature 'f' .*KeyError: 'lost'"):
        collect_edits((Feature(name="f", file_collectors=(on_file,)),), schema)
    reader = Feature(name="u", unit_collectors=(on_unit,), site_bound=lambda view: 0)
    with pytest.raises(FileMigrationError, match=r"feature 'u'.*KeyError: 'lost'") as e:
        _migrate((("a.qvr", _program(1)), ("b.qvr", _program(2))), reader)
    assert [error.path for error in e.value.each()] == ["a.qvr", "b.qvr"]


def test_a_refusal_located_in_another_file_keeps_that_file() -> None:
    """A file's own refusal is not joined with one a collector found elsewhere."""

    def refuse_here(view: SchemaView, context: FileContext) -> list[Edit]:
        """Refuse the first file."""
        if context.path == "a.qvr":
            raise MigrationError("line 1, column 1: here")
        return []

    def refuse_there(view: SchemaView, context: FileContext) -> list[Edit]:
        """Refuse the second file from the first."""
        if context.path == "a.qvr":
            raise FileMigrationError("b.qvr", "line 2, column 1: there")
        return []

    readers = [
        Feature(name=name, unit_collectors=(collector,), site_bound=lambda view: 0)
        for name, collector in (("here", refuse_here), ("there", refuse_there))
    ]
    with pytest.raises(FileMigrationError) as raised:
        _migrate((("a.qvr", _program(1)), ("b.qvr", _program(2))), *readers)
    assert [(error.path, str(error)) for error in raised.value.each()] == [
        ("a.qvr", "line 1, column 1: here"),
        ("b.qvr", "line 2, column 1: there"),
    ]


@pytest.mark.parametrize("path", ["<source>", "main.qvr", "page.qvr.md#block"])
def test_a_source_that_is_no_file_reads_nothing_of_the_working_directory(
    path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a migration of source text answers does not turn on where it runs."""
    helper = "export define two() : Int !{} =\n    return 2\n"
    (tmp_path / "helper.qvr").write_text(helper)
    monkeypatch.chdir(tmp_path)
    source = b"import helper\n"
    unit = MigrationUnit.of(((path, source),))
    with pytest.raises(MigrationError, match="no module helper"):
        unit.graph(path)
    beside = MigrationUnit.of(((path, source),), roots=(str(tmp_path),))
    assert ("helper",) in [item.path for item in beside.graph(path).loaded]
    (tmp_path / "written.qvr").write_bytes(source)
    written = MigrationUnit.of((("written.qvr", source),))
    assert ("helper",) in [item.path for item in written.graph("written.qvr").loaded]


def test_a_single_pass_runs_once_per_file_after_other_edits_and_again_on_a_fresh_unit() -> (
    None
):
    """A deferred edit does not consume a pass. A completed pass covers both sites."""

    def decrement(view: SchemaView, context: FileContext) -> list[Edit]:
        del context
        return [
            replace_span(view, vid, str(value - 1))
            for vid, value in _levels(view)
            if value
        ]

    single = Feature(
        name="decrement",
        unit_collectors=(decrement,),
        site_bound=lambda view: 1,
        once_per_file=True,
        reads_settled=True,
    )

    def both(value: int) -> bytes:
        return _program(value) + b"\n" + _program(value).replace(b"level", b"other")

    files = (("a.qvr", both(1)), ("b.qvr", both(3)))
    for order in ((single, RAISE), (RAISE, single)):
        result = _migrate(files, *order)
        assert [file.source for file in result.files] == [both(2), both(2)]
