"""``qvr bump --against`` a published release, a version, or a member tag.

A package published at the root of its repository moves into
``packages/x`` and gains an export. Each way of naming the old release
compares the new package against the root-layout commit: the release's
record (``@alice.test/x@0.3.0``), the signed-in publisher's version
(``0.3.0``), and the member tag (``x/v0.3.0``) at which the package sat
at the repository root. The fake network of ``test_atproto_index`` serves
the records.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

from quivers.cli import main  # noqa: E402
from quivers.packages import atindex, release  # noqa: E402
from quivers.packages.atrepo import actor_of  # noqa: E402
from quivers.packages.git import GitCache  # noqa: E402
from quivers.packages.manifest import read_manifest  # noqa: E402
from quivers.packages.release import (  # noqa: E402
    ComparisonError,
    bump,
    previous_version,
    publish_record,
)
from quivers.packages.versions import Version  # noqa: E402

from tests.packages._support import (  # noqa: E402
    bare_clone,
    cache_at,
    commit_all,
    git,
    isolate_git,
    package_manifest,
    write_package,
)
from tests.packages.test_atproto_index import ALICE, FakeNetwork  # noqa: E402

OLD = """export define value() : Real !{} =
    return 1.0
"""

NEW = (
    OLD
    + """
export define other() : Real !{} =
    return 2.0
"""
)


class Moved:
    """The repository, its bare clone, and the package's new directory."""

    def __init__(self, working: Path, url: str, package: Path, cache: GitCache) -> None:
        self.working = working
        self.url = url
        self.package = package
        self.cache = cache


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeNetwork:
    isolate_git(monkeypatch, tmp_path)
    fake = FakeNetwork()
    monkeypatch.setattr(
        atindex, "connect_repository", lambda url: fake.repository(actor_of(url))
    )
    monkeypatch.setattr(
        release,
        "connect_owned_repository",
        lambda url: fake.repository(ALICE if url is None else actor_of(url)),
    )
    return fake


@pytest.fixture
def moved(network: FakeNetwork, tmp_path: Path) -> Moved:
    """x 0.3.0 published from the repository root, then moved to packages/x."""
    working = tmp_path / "grammars"
    write_package(
        working, package_manifest("x", "0.3.0", modules=("x.lib",)), {"x.lib": OLD}
    )
    commit_all(working, "x 0.3.0", tag="x/v0.3.0")
    url = bare_clone(working, tmp_path / "grammars.git")
    publish_record(
        f"at://{ALICE}",
        url,
        "x/v0.3.0",
        cache_at(tmp_path, "publisher"),
        repository=network.repository(ALICE),
    )
    (working / "qvr.toml").unlink()
    shutil.rmtree(working / "x")
    package = working / "packages" / "x"
    write_package(
        package, package_manifest("x", "0.4.0", modules=("x.lib",)), {"x.lib": NEW}
    )
    commit_all(working, "move x into packages/x")
    return Moved(working, url, package, cache_at(tmp_path))


@pytest.mark.parametrize("against", ("@alice.test/x@0.3.0", "0.3.0", "x/v0.3.0"))
def test_bump_compares_against_the_root_layout_release(
    moved: Moved, against: str
) -> None:
    """Every form reaches the release published from the repository root.

    Mutation caught: reading a revision at the package's current relative
    path (``packages/x`` did not exist at ``x/v0.3.0``), or resolving a
    published release by anything but its record's commit and subdir.
    """
    compared = previous_version(moved.package, against, moved.cache)
    assert (compared.entry is not None) == (against != "x/v0.3.0")
    directory = Path(compared.directory)
    assert (directory / "x" / "lib.qvr").read_text() == OLD
    assert read_manifest(directory).version == Version.parse("0.3.0")
    diff = bump(moved.package, compared, moved.cache, emit_lens=False)
    assert diff.old_version == Version.parse("0.3.0")
    assert diff.level == "minor"
    assert [(change.category, change.symbol) for change in diff.changes] == [
        ("added", "x.lib.other")
    ]


def test_qvr_bump_against_a_member_tag(
    moved: Moved, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(moved.package)
    monkeypatch.setattr(sys, "argv", ["qvr", "bump", "--against", "x/v0.3.0"])
    assert main() == 0
    assert "a minor change from 0.3.0" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("against", "code"),
    (
        ("@alice.test/x@0.9.0", "bump-version-unpublished"),
        ("9.9.9", "bump-version-unpublished"),
        ("@alice.test/x", "bump-reference-malformed"),
        ("@alice.test/x@not-a-version", "bump-reference-malformed"),
    ),
)
def test_an_unknown_release_is_refused_with_its_code(
    moved: Moved, against: str, code: str
) -> None:
    with pytest.raises(ComparisonError) as raised:
        previous_version(moved.package, against, moved.cache)
    assert raised.value.code == code
    assert str(raised.value).startswith(f"{code}: ")


def test_a_revision_without_the_package_is_refused(moved: Moved) -> None:
    git(moved.working, "checkout", "--quiet", "--orphan", "empty")
    git(moved.working, "rm", "-r", "--quiet", "--cached", ".")
    (moved.working / "README.md").write_text("nothing here\n")
    git(moved.working, "add", "README.md")
    git(moved.working, "commit", "--quiet", "-m", "no package")
    git(moved.working, "tag", "empty/v1")
    git(moved.working, "checkout", "--quiet", "--force", "main")
    with pytest.raises(ComparisonError) as raised:
        previous_version(moved.package, "empty/v1", moved.cache)
    assert raised.value.code == "bump-package-absent"


def test_a_revision_with_two_packages_of_the_name_is_refused(moved: Moved) -> None:
    """Two candidate manifests, neither at the package's place, are ambiguous.

    Mutation caught: picking the first manifest found.
    """
    git(moved.working, "checkout", "--quiet", "-b", "twice", "x/v0.3.0")
    write_package(
        moved.working / "copy",
        package_manifest("x", "0.3.0", modules=("x.lib",)),
        {"x.lib": OLD},
    )
    commit_all(moved.working, "a second x", tag="twice/v1")
    git(moved.working, "checkout", "--quiet", "main")
    with pytest.raises(ComparisonError) as raised:
        previous_version(moved.package, "twice/v1", moved.cache)
    assert raised.value.code == "bump-package-ambiguous"
    assert "(., copy)" in str(raised.value)


def test_the_package_at_its_own_place_wins_over_another_of_the_name(
    moved: Moved,
) -> None:
    """With the package at its current place, a copy elsewhere is not ambiguous.

    Mutation caught: refusing whenever several manifests share the name.
    """
    write_package(
        moved.working / "vendor" / "x",
        package_manifest("x", "0.1.0", modules=("x.lib",)),
        {"x.lib": OLD},
    )
    commit_all(moved.working, "vendor a copy", tag="vendored")
    directory = Path(previous_version(moved.package, "vendored", moved.cache).directory)
    assert read_manifest(directory).version == Version.parse("0.4.0")
