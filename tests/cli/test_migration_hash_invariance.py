"""The gate that every syntactic migration hop preserves every core hash.

The fast tests prove what the gate rejects with hops written for the purpose:
a hop that renames consistently passes, a hop that changes a constant or
renames inconsistently fails even though its output parses, a declared
semantic hop is not held to the invariant, and a hop that cannot read a file
is not tested on it. The slow test runs every hop of the chain, and every
feature of the release hop, over the whole corpus.
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest

from quivers.cli.migrations import CHAIN, FEATURE_HOPS
from quivers.cli.migrations import v0_72_0_to_v0_73_0 as release
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop_97_98
from quivers.cli.migrations._common import MigrationError
from quivers.incremental.migration_gate import (
    CORPUS_ROOTS,
    GateHop,
    _prepare_corpus,
    check_migration_invariance,
    corpus_files,
    default_hops,
)

ROOT = Path(__file__).resolve().parents[2]

PROGRAM = """\
object Resp : FinSet 6

define shift(v : Real) : Real !{} =
    return v + 1.0

object Values : Real 1

program model : Resp -> Values
    let level <- sample Normal(loc=0.0, scale=5.0)
    let moved <- shift(level)
    observe y : Resp <- Normal(loc=moved, scale=1.0)
    return y

export model
"""


def corpus(tmp_path: Path) -> list[Path]:
    path = tmp_path / "model.qvr"
    path.write_text(PROGRAM)
    return [path]


def hop(rewrite, *, semantic: str = "") -> GateHop:
    return GateHop(source="old", target="new", migrate=rewrite, semantic=semantic)


def rename(text: bytes, mapping: dict[str, str]) -> bytes:
    return re.sub(
        rb"\b[A-Za-z_][A-Za-z0-9_]*\b",
        lambda match: mapping.get(
            match.group(0).decode(), match.group(0).decode()
        ).encode(),
        text,
    )


def statuses(tmp_path: Path, step: GateHop) -> list[str]:
    report = check_migration_invariance(corpus(tmp_path), hops=[step])
    return [outcome.status for outcome in report.outcomes]


def test_a_shared_baseline_still_checks_each_rewrite_and_expires_with_the_corpus(
    tmp_path,
):
    files = corpus(tmp_path)
    check = _prepare_corpus(files)
    change = hop(lambda text: text.replace(b"v + 1.0", b"v + 2.0"))
    assert check([hop(lambda text: text)]).ok
    assert not check([change]).ok
    assert not check([change]).ok
    files[0].write_bytes(change.migrate(files[0].read_bytes()))
    assert check_migration_invariance(files, hops=[change]).ok


def test_a_consistent_renaming_hop_preserves_every_hash(tmp_path: Path) -> None:
    step = hop(
        lambda text: rename(
            text, {"shift": "bump", "level": "lvl", "Resp": "Rows", "v": "w"}
        )
    )
    report = check_migration_invariance(corpus(tmp_path), hops=[step])
    assert [outcome.status for outcome in report.outcomes] == ["preserved"]
    assert report.ok


def test_a_reformatting_hop_preserves_every_hash(tmp_path: Path) -> None:
    step = hop(lambda text: b"# migrated\n" + text.replace(b"    ", b"        "))
    assert statuses(tmp_path, step) == ["preserved"]


def test_a_hop_that_changes_a_constant_fails_the_gate(tmp_path: Path) -> None:
    step = hop(lambda text: text.replace(b"v + 1.0", b"v + 2.0"))
    report = check_migration_invariance(corpus(tmp_path), hops=[step])
    assert [outcome.status for outcome in report.outcomes] == ["changed"]
    assert not report.ok
    assert "computation" in report.failures[0].detail
    assert any(line.startswith("FAIL old -> new") for line in report.summary_lines())


def test_a_hop_that_renames_inconsistently_fails_the_gate(tmp_path: Path) -> None:
    def capture(text: bytes) -> bytes:
        return text.replace(b"loc=moved", b"loc=level")

    assert statuses(tmp_path, hop(capture)) == ["changed"]


def test_a_declared_semantic_hop_is_not_held_to_the_invariant(tmp_path: Path) -> None:
    step = hop(
        lambda text: text.replace(b"v + 1.0", b"v + 2.0"), semantic="changes shift"
    )
    report = check_migration_invariance(corpus(tmp_path), hops=[step])
    assert [outcome.status for outcome in report.outcomes] == ["semantic"]
    assert report.ok


def test_a_hop_that_cannot_read_a_file_does_not_test_it(tmp_path: Path) -> None:
    def refuse(text: bytes) -> bytes:
        raise MigrationError("line 1, column 1: not this revision's surface")

    assert statuses(tmp_path, hop(refuse)) == ["rejected"]


def test_a_hop_whose_output_does_not_check_does_not_test_it(tmp_path: Path) -> None:
    assert statuses(tmp_path, hop(lambda text: text + b"\nprogram broken")) == [
        "rejected"
    ]


def test_an_untouched_file_is_identical(tmp_path: Path) -> None:
    assert statuses(tmp_path, hop(lambda text: text)) == ["identical"]


def test_files_that_do_not_check_are_reported_not_used(tmp_path: Path) -> None:
    broken = tmp_path / "broken.qvr"
    broken.write_text("program nope : Missing -> Missing\n    return x\n")
    report = check_migration_invariance([broken], hops=[hop(lambda text: text)])
    assert report.files == () and len(report.unchecked) == 1 and report.outcomes == ()


def test_the_corpus_passes_over_package_caches(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / "nested").mkdir(parents=True)
    (project / "main.qvr").write_text(PROGRAM)
    (project / "nested" / "part.qvr").write_text(PROGRAM)
    (project / ".qvr" / "packages" / "src").mkdir(parents=True)
    (project / ".qvr" / "packages" / "src" / "fetched.qvr").write_text(PROGRAM)
    (project / "nested" / ".qvr").mkdir()
    (project / "nested" / ".qvr" / "fetched.qvr").write_text(PROGRAM)
    (project / "directory.qvr").mkdir()
    assert corpus_files([str(project)]) == (
        project / "main.qvr",
        project / "nested" / "part.qvr",
    )
    named = project / ".qvr" / "packages" / "src" / "fetched.qvr"
    assert corpus_files([str(named)]) == (named,)


def test_the_default_steps_cover_every_hop_and_release_feature() -> None:
    steps = default_hops()
    whole = [(step.source, step.target) for step in steps if not step.feature]
    assert whole == list(zip(CHAIN, CHAIN[1:]))
    features = sorted(
        (step.source, step.target, step.feature) for step in steps if step.feature
    )
    assert features == sorted(
        (*pair, feature.name)
        for pair, hop_features in FEATURE_HOPS.items()
        for feature in hop_features
    )
    for built in (release, hop_97_98):
        pair = (built.SOURCE_REVISION, built.TARGET_REVISION)
        assert [name for *step, name in features if tuple(step) == pair] == sorted(
            feature.name for feature in built.FEATURES
        )


def _steps() -> list[GateHop]:
    return list(default_hops())


@pytest.fixture(scope="module")
def checked_corpus():
    # Every step in this module reads the same immutable checkout. Keep the
    # baseline only for this module, even when the worker runs other suites.
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(ROOT)
        return _prepare_corpus(corpus_files(CORPUS_ROOTS))


@pytest.mark.slow
@pytest.mark.parametrize("step", _steps(), ids=lambda step: step.label)
def test_every_syntactic_hop_preserves_every_core_hash_over_the_corpus(
    step: GateHop, monkeypatch: pytest.MonkeyPatch, checked_corpus
) -> None:
    monkeypatch.chdir(ROOT)
    report = checked_corpus([step])
    assert len(report.files) >= 200
    assert report.ok, "\n".join(report.summary_lines())
