"""Interface diffs classified into semantic versions, one test per category.

Each case edits one thing in a package and checks the change ``qvr bump``
reports, its level, and the version it requires; a proposed version that
understates the change is refused naming the change.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.packages.bump import BumpError, InterfaceDiff, diff_interfaces
from quivers.packages.interface import PackageInterface
from quivers.packages.lenses import DependencyLens
from quivers.packages.release import (
    LENS_DIRECTORY,
    ComparedVersion,
    bump,
    lens_file,
    package_version_interface,
)
from quivers.packages.versions import Version

from tests.packages._support import (
    cache_at,
    commit_all,
    isolate_git,
    package_manifest,
    write_package,
)

MODEL = """object Obs : FinSet 4

object Wide : FinSet 6

export family World : Type
    constructor Wet : World
    constructor Dry : World

export define weight(w : World) : Real !{} =
    case w motive => Real
        Wet =>
            return 1.0
        Dry =>
            return 0.5

export define scaled(x : Real) : Real !{} =
    return x * 2.0

object Values : Real 1

export program model(scale : Real) : Obs -> Values
    let prior <- sample Normal(loc=0.0, scale=1.0)
    let theta <- sample Normal(loc=prior, scale=scale)
    return theta

export program fit : Obs -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Obs <- Normal(loc=mu, scale=0.5)
    return mu
"""

EFFECTS = """instance random : Random

export define coin(p : Real) : Bool !{random} =
    perform random.sample[Bool](site("coin"), Bernoulli(probs=p))
"""

MODULES = ("lib.effects", "lib.model")


def test_index_constructors_have_an_identity_and_a_shape(tmp_path: Path) -> None:
    """Direct and re-exported index constructors retain their arity."""
    cache = cache_at(tmp_path)

    def interface(name: str, argument: str) -> PackageInterface:
        directory = write_package(
            tmp_path / name,
            package_manifest("lib", "1.0.0", modules=("lib", "lib.dir")),
            {
                "lib": "export import lib.dir as C\n",
                "lib.dir": f"export index Dir = Fwd | Bwd{argument}\n",
            },
        )
        return package_version_interface(directory, cache).interface

    original = interface("original", "")
    assert original == interface("copy", "")
    changed = interface("changed", "(Dir)")
    for prefix in ("lib", "lib.dir"):
        forward = original.symbol(f"{prefix}.Fwd")
        backward = original.symbol(f"{prefix}.Bwd")
        recursive = changed.symbol(f"{prefix}.Bwd")
        assert forward and backward and recursive
        assert forward.kind == backward.kind == recursive.kind == "constructor"
        assert forward.identity != backward.identity
        assert forward.type == backward.type
        assert backward.type != recursive.type
        assert backward.identity != recursive.identity


def _package(directory: Path, model: str, effects: str = EFFECTS) -> Path:
    return write_package(
        directory,
        package_manifest("lib", "1.0.0", modules=MODULES),
        {"lib.model": model, "lib.effects": effects},
    )


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> PackageInterface:
    directory = _package(tmp_path_factory.mktemp("base") / "lib", MODEL)
    return package_version_interface(directory, cache_at(directory.parent)).interface


def _diff(
    base: PackageInterface, tmp_path: Path, model: str, effects: str = EFFECTS
) -> InterfaceDiff:
    directory = _package(tmp_path / "lib", model, effects)
    new = package_version_interface(directory, cache_at(tmp_path)).interface
    return diff_interfaces(base, new)


def _changes(diff: InterfaceDiff) -> set[tuple[str, str, str]]:
    return {(change.level, change.category, change.symbol) for change in diff.changes}


def test_an_unchanged_interface_needs_no_new_version(
    base: PackageInterface, tmp_path: Path
) -> None:
    diff = _diff(base, tmp_path, MODEL + "\n# only a comment\n")
    assert diff.changes == ()
    assert diff.level == "none"
    assert diff.required() == Version.parse("1.0.0")
    assert diff.lens.is_identity()


def test_a_removed_export_is_major(base: PackageInterface, tmp_path: Path) -> None:
    removed = MODEL.replace(
        "export define scaled(x : Real) : Real !{} =\n    return x * 2.0\n\n", ""
    )
    diff = _diff(base, tmp_path, removed)
    assert _changes(diff) == {("major", "removed", "lib.model.scaled")}
    assert diff.required() == Version.parse("2.0.0")
    assert diff.lens.removed == ("lib.model.scaled",)


def test_a_renamed_export_is_major_with_a_lens(
    base: PackageInterface, tmp_path: Path
) -> None:
    diff = _diff(base, tmp_path, MODEL.replace("scaled", "doubled"))
    assert _changes(diff) == {("major", "renamed", "lib.model.scaled")}
    assert diff.lens.image("lib.model.scaled") == "lib.model.doubled"


def test_a_renamed_family_keeps_every_type_over_it(
    base: PackageInterface, tmp_path: Path
) -> None:
    diff = _diff(base, tmp_path, re.sub(r"\bWorld\b", "Domain", MODEL))
    assert _changes(diff) == {("major", "renamed", "lib.model.World")}


def test_a_renamed_sample_site_is_major(base: PackageInterface, tmp_path: Path) -> None:
    diff = _diff(base, tmp_path, MODEL.replace("prior", "center"))
    assert _changes(diff) == {("major", "renamed", "lib.model.model.prior")}
    assert diff.lens.image("lib.model.model.prior") == "lib.model.model.center"


def test_a_changed_computation_type_is_major(
    base: PackageInterface, tmp_path: Path
) -> None:
    changed = MODEL.replace(
        "scaled(x : Real) : Real !{} =\n    return x * 2.0",
        "scaled(x : Real, y : Real) : Real !{} =\n    return x * y",
    )
    diff = _diff(base, tmp_path, changed)
    assert _changes(diff) == {("major", "type", "lib.model.scaled")}


def test_a_changed_family_shape_is_major(
    base: PackageInterface, tmp_path: Path
) -> None:
    changed = MODEL.replace(
        "    constructor Dry : World\n",
        "    constructor Dry : World\n    constructor Foggy : World\n",
    ).replace(
        "        Dry =>\n            return 0.5",
        "        Dry =>\n            return 0.5\n        Foggy =>\n            return 0.0",
    )
    diff = _diff(base, tmp_path, changed)
    assert ("major", "type", "lib.model.World") in _changes(diff)
    assert ("minor", "added", "lib.model.Foggy") in _changes(diff)
    assert diff.level == "major"


def test_a_changed_effect_row_is_major(base: PackageInterface, tmp_path: Path) -> None:
    pure = "export define coin(p : Real) : Bool !{} =\n    return true\n"
    diff = _diff(base, tmp_path, MODEL, pure)
    assert ("major", "effects", "lib.effects.coin") in _changes(diff)
    assert diff.level == "major"


HANDLER = """instance random : Random

export effect Choice
    pick : Real -> Bool

export handler choose[X : Type] for Choice : X -> X with (kept : Bool) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    pick(p : Real) resumes 1 =>
        resume(true) with (kept)
"""


@pytest.fixture(scope="module")
def handled(tmp_path_factory: pytest.TempPathFactory) -> PackageInterface:
    """The interface of a package that exports a handler."""
    directory = _package(tmp_path_factory.mktemp("handled") / "lib", MODEL, HANDLER)
    return package_version_interface(directory, cache_at(directory.parent)).interface


@pytest.mark.parametrize(
    ("edits", "expected"),
    [
        ((), None),
        ((("[X : Type]", "[Y : Type]"), ("X -> X", "Y -> Y"), ("value", "v")), None),
        ((("resume(true)", "resume(kept)"),), "body"),
        ((("resumes 1", "resumes omega"),), "type"),
        ((("X -> X", "X -> Bool"), ("return value\n", "return true\n")), "type"),
        (
            (
                (
                    "implementation=authored",
                    "implementation=authored, introduces=!{random}",
                ),
                (
                    "        resume(true)",
                    '        let b <- perform random.sample[Bool](site("b"), '
                    "Bernoulli(probs=p))\n        resume(b)",
                ),
            ),
            "effects",
        ),
    ],
    ids=["same", "renamed", "body", "grade", "answer", "introduced"],
)
def test_a_handler_is_compared_by_its_signature_and_its_body(
    handled: PackageInterface,
    tmp_path: Path,
    edits: tuple[tuple[str, str], ...],
    expected: str | None,
) -> None:
    text = HANDLER
    for old, new in edits:
        assert old in text
        text = text.replace(old, new)
    changes = _changes(_diff(handled, tmp_path, MODEL, text))
    if expected is None:
        assert changes == set()
    else:
        assert {category for _, category, _ in changes} == {expected}
        assert {symbol for _, _, symbol in changes} == {"lib.effects.choose"}


def test_a_changed_site_support_is_major(
    base: PackageInterface, tmp_path: Path
) -> None:
    changed = MODEL.replace(
        "let prior <- sample Normal(loc=0.0, scale=1.0)",
        "let prior <- sample HalfNormal(scale=1.0)",
    )
    diff = _diff(base, tmp_path, changed)
    assert ("major", "support", "lib.model.model.prior") in _changes(diff)


def test_a_changed_data_index_type_is_major(
    base: PackageInterface, tmp_path: Path
) -> None:
    changed = MODEL.replace("observe y : Obs <-", "observe y : Wide <-")
    diff = _diff(base, tmp_path, changed)
    assert ("major", "index", "lib.model.fit.y") in _changes(diff)


def test_an_added_export_is_minor(base: PackageInterface, tmp_path: Path) -> None:
    added = (
        MODEL + "\nexport define tripled(x : Real) : Real !{} =\n    return x * 3.0\n"
    )
    diff = _diff(base, tmp_path, added)
    assert _changes(diff) == {("minor", "added", "lib.model.tripled")}
    assert diff.required() == Version.parse("1.1.0")


def test_an_added_sample_site_with_a_default_is_minor(
    base: PackageInterface, tmp_path: Path
) -> None:
    added = MODEL.replace(
        "    let theta <- sample Normal(loc=prior, scale=scale)\n",
        "    let theta <- sample Normal(loc=prior, scale=scale)\n"
        "    let spare <- sample Normal(loc=0.0, scale=1.0)\n",
    )
    diff = _diff(base, tmp_path, added)
    assert ("minor", "added-site", "lib.model.model.spare") in _changes(diff)
    assert diff.level == "minor"


def test_an_added_observed_site_is_major(
    base: PackageInterface, tmp_path: Path
) -> None:
    added = MODEL.replace(
        "    let theta <- sample Normal(loc=prior, scale=scale)\n",
        "    let theta <- sample Normal(loc=prior, scale=scale)\n"
        "    observe z : Obs <- Normal(loc=theta, scale=1.0)\n",
    )
    diff = _diff(base, tmp_path, added)
    assert ("major", "added-site", "lib.model.model.z") in _changes(diff)
    assert ("major", "added", "lib.model.model.z") not in _changes(diff)


def test_a_changed_body_of_a_fitted_program_is_minor_and_reported(
    base: PackageInterface, tmp_path: Path
) -> None:
    changed = MODEL.replace("Normal(loc=mu, scale=0.5)", "Normal(loc=mu, scale=0.7)")
    diff = _diff(base, tmp_path, changed)
    assert _changes(diff) == {("minor", "fitted-body", "lib.model.fit")}
    assert diff.required() == Version.parse("1.1.0")


def test_a_changed_body_under_the_same_interface_is_a_patch(
    base: PackageInterface, tmp_path: Path
) -> None:
    changed = MODEL.replace("return x * 2.0", "return x + x")
    diff = _diff(base, tmp_path, changed)
    assert _changes(diff) == {("patch", "body", "lib.model.scaled")}
    assert diff.required() == Version.parse("1.0.1")


def test_a_version_that_understates_the_change_is_refused(
    base: PackageInterface, tmp_path: Path
) -> None:
    removed = MODEL.replace(
        "export define scaled(x : Real) : Real !{} =\n    return x * 2.0\n\n", ""
    )
    diff = _diff(base, tmp_path, removed)
    with pytest.raises(BumpError) as raised:
        diff.check(Version.parse("1.1.0"))
    message = str(raised.value)
    assert "lib 1.1.0 understates the change from 1.0.0" in message
    assert "at least 2.0.0" in message
    assert "lib.model.scaled: the computation was removed" in message
    with pytest.raises(BumpError, match="does not follow 1.0.0"):
        diff.check(Version.parse("1.0.0"))
    diff.check(Version.parse("2.0.0"))
    diff.check(Version.parse("3.0.0"))


def _qvr(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["qvr", *arguments])
    return main()


def test_qvr_bump_compares_against_a_tag_writes_the_version_and_emits_the_lens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    isolate_git(monkeypatch, tmp_path)
    repository = tmp_path / "repo"
    package = _package(repository / "lib", MODEL)
    commit_all(repository, "lib 1.0.0", tag="v1.0.0")
    _package(package, MODEL.replace("prior", "center"))
    monkeypatch.chdir(package)

    assert _qvr(monkeypatch, "bump", "--against", "v1.0.0", "--to", "1.1.0") == 1
    error = capsys.readouterr().err
    assert "understates the change" in error
    assert "lib.model.model.prior: the site:sample was renamed" in error

    assert _qvr(monkeypatch, "bump", "--against", "v1.0.0", "--write") == 0
    out = capsys.readouterr().out
    assert "the next version is 2.0.0" in out
    assert 'version = "2.0.0"' in (package / "qvr.toml").read_text()
    emitted = (
        package
        / LENS_DIRECTORY
        / lens_file("lib", Version.parse("1.0.0"), Version.parse("2.0.0"))
    )
    lens = DependencyLens.from_json(emitted.read_text())
    assert lens.image("lib.model.model.prior") == "lib.model.model.center"
    assert lens.new_version == Version.parse("2.0.0")

    assert _qvr(monkeypatch, "bump", "--against", "v1.0.0", "--json") == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["level"], report["required"]) == ("major", "2.0.0")


def test_bump_refuses_a_manifest_version_that_understates_the_change(
    tmp_path: Path,
) -> None:
    old = _package(tmp_path / "old" / "lib", MODEL)
    new = _package(tmp_path / "new" / "lib", MODEL.replace("scaled", "doubled"))
    (new / "qvr.toml").write_text(
        package_manifest("lib", "1.0.1", modules=MODULES), encoding="utf-8"
    )
    with pytest.raises(BumpError, match="lib 1.0.1 understates the change"):
        bump(new, ComparedVersion(directory=str(old)), cache_at(tmp_path))
