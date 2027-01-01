"""``qvr ci``: repository layout, source staging, and the release gates.

Every gate is shown refusing its mutation: a member outside the members
directory, a member named unlike its directory, a sibling declared by short
name or by another publisher, an unsatisfied sibling minimum, a cycle, an
understated workspace version, a member tag or another version's tag on the
release, a bootstrap path naming another package, an unused pin, and a
required-job set missing one member or one system. A source check divided
among jobs is shown to test what the undivided one tests. The release functions
run against an in-memory record repository; nothing reaches the network.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.packages import atindex, ci
from quivers.packages._grant_requests import request_key
from quivers.packages._pin_reads import PinRead, PinReads, PinRequest
from quivers.packages.atnames import (
    COLLECTION,
    PACKAGE_COLLECTION,
    WORKSPACE_COLLECTION,
    WORKSPACE_ENTRY_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    WORKSPACE_REQUEST_COLLECTION,
    PackageName,
    package_uri,
)
from quivers.packages.atrepo import JsonObject, JsonValue, StoredRecord
from quivers.packages.atworkspace import workspace_uri
from quivers.packages.git import GitCache
from quivers.packages.index import IndexEntry, IndexRequirement
from quivers.packages.lockfile import LockedModule, LockedPackage, read_lockfile
from quivers.packages.release import content_entry, record_pin
from quivers.packages.surface import SurfaceError, running_surface
from quivers.packages.versions import Version
from quivers.packages.workspace import Workspace

from tests.packages._records import CREATED, workspace_value
from tests.packages._support import commit_all, git, isolate_git

DID = "did:plc:" + "a" * 24
OTHER = "did:plc:" + "b" * 24
INDEX = "did:plc:" + "c" * 24
SLUG = "example/grammars"
GRAMMAR = PackageName(member="grammar", workspace="grammars")
URL = f"https://github.com/{SLUG}.git"


@pytest.fixture(autouse=True)
def _git_identity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    isolate_git(monkeypatch, tmp_path)


def _member(
    root: Path,
    name: str,
    version: str = "0.1.0",
    dependencies: Mapping[str, str] | None = None,
    *,
    directory: str = "",
) -> Path:
    path = root / (directory or f"packages/{name}")
    (path / name).mkdir(parents=True, exist_ok=True)
    lines = [
        "[package]",
        f'name = "{name}"',
        f'version = "{version}"',
        f'modules = ["{name}"]',
        "",
        "[dependencies]",
    ]
    for dependency, declaration in (dependencies or {}).items():
        lines.append(f"{dependency} = {declaration}")
    (path / "qvr.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (path / f"{name}.qvr.md").write_text(f"# {name}\n", encoding="utf-8")
    (path / "README.md").write_text(f"See [{name}]({name}.qvr.md).\n", encoding="utf-8")
    return path


def _sibling(
    name: str,
    version: str = "0.1.0",
    publisher: str = DID,
    *,
    workspace: str = "grammars",
) -> str:
    return f'{{ version = "{version}", package = "@{publisher}/{workspace}/{name}" }}'


def _workspace(
    root: Path,
    members: Mapping[str, Mapping[str, str]],
    *,
    version: str = "0.1.0",
    extra: str = "",
) -> Path:
    for name, dependencies in members.items():
        _member(root, name, dependencies=dependencies)
    listed = ", ".join(f'"packages/{name}"' for name in members)
    (root / "qvr-workspace.toml").write_text(
        f'[workspace]\nname = "grammars"\nmembers = [{listed}]\n', encoding="utf-8"
    )
    (root / ".github").mkdir(exist_ok=True)
    (root / ".github" / "qvr-ci.toml").write_text(
        "[release]\n"
        f'repository = "{SLUG}"\n'
        'branch = "main"\n'
        f'publisher = "{DID}"\n'
        f'index = "{INDEX}"\n'
        f'version = "{version}"\n'
        'display_name = "Grammars"\n'
        'description = "Grammar formalisms."\n' + extra,
        encoding="utf-8",
    )
    return root


GRAMMARS = {
    "grammar": {},
    "categorial": {"grammar": _sibling("grammar")},
    "ccg": {"grammar": _sibling("grammar"), "categorial": _sibling("categorial")},
}


@pytest.fixture
def grammars(tmp_path: Path) -> Path:
    return _workspace(tmp_path / "grammars", GRAMMARS)


def _config(root: Path) -> ci.CiConfig:
    return ci.read_config(root)


# Layout -------------------------------------------------------------------


def test_layout_lists_members_in_dependency_order(
    grammars: Path, tmp_path: Path
) -> None:
    output = tmp_path / "github-output"
    checks = ci.layout(
        grammars,
        _config(grammars),
        previous=lambda: None,
        environ={"GITHUB_OUTPUT": str(output)},
    )
    assert checks == ("grammar", "categorial", "ccg")
    assert output.read_text() == 'members=["grammar", "categorial", "ccg"]\n'


def test_member_outside_the_members_directory(grammars: Path) -> None:
    _member(grammars, "mg", directory="extras/mg")
    (grammars / "qvr-workspace.toml").write_text(
        '[workspace]\nname = "grammars"\nmembers = ["packages/grammar", "extras/mg"]\n'
    )
    with pytest.raises(ci.CiError, match="directly under packages/"):
        ci.member_manifests(grammars, _config(grammars))


def test_member_named_unlike_its_directory(grammars: Path) -> None:
    manifest = grammars / "packages" / "ccg" / "qvr.toml"
    manifest.write_text(manifest.read_text().replace('name = "ccg"', 'name = "cg"'))
    with pytest.raises(ci.CiError, match="directory is its package name"):
        ci.member_manifests(grammars, _config(grammars))


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        ('"0.1.0"', "is a sibling and must be declared"),
        (_sibling("grammar", publisher=OTHER), "is a sibling and must be declared"),
        (_sibling("grammar", workspace="logics"), "is a sibling and must be declared"),
        (
            f'{{ version = "0.1.0", package = "@{DID}/grammar" }}',
            f'"@{DID}/grammars/grammar"',
        ),
        (
            '{ version = "0.1.0", package = "grammars/grammar" }',
            "is a sibling and must be declared",
        ),
        (
            '{ version = "0.1.0", index = "default" }',
            "is a sibling and must be declared",
        ),
        ('{ path = "../grammar" }', "path dependency"),
    ],
    ids=[
        "short-name",
        "other-publisher",
        "other-workspace",
        "no-workspace",
        "no-publisher",
        "index",
        "path",
    ],
)
def test_sibling_declarations(grammars: Path, declaration: str, message: str) -> None:
    manifest = grammars / "packages" / "categorial" / "qvr.toml"
    manifest.write_text(manifest.read_text().replace(_sibling("grammar"), declaration))
    config = _config(grammars)
    with pytest.raises(ci.CiError, match=message):
        ci.ordered_members(ci.member_manifests(grammars, config), DID)


def test_sibling_minimum_must_be_satisfied(grammars: Path) -> None:
    manifest = grammars / "packages" / "categorial" / "qvr.toml"
    manifest.write_text(
        manifest.read_text().replace(_sibling("grammar"), _sibling("grammar", "0.1.2"))
    )
    with pytest.raises(ci.CiError, match="version 0.1.0 does not satisfy"):
        ci.ordered_members(ci.member_manifests(grammars, _config(grammars)), DID)
    grammar = grammars / "packages" / "grammar" / "qvr.toml"
    grammar.write_text(grammar.read_text().replace('"0.1.0"', '"0.2.0"', 1))
    with pytest.raises(ci.CiError, match="version 0.2.0 does not satisfy"):
        ci.ordered_members(ci.member_manifests(grammars, _config(grammars)), DID)
    grammar.write_text(grammar.read_text().replace('"0.2.0"', '"0.1.3"', 1))
    ordered = ci.ordered_members(ci.member_manifests(grammars, _config(grammars)), DID)
    assert [member.name for member in ordered] == ["grammar", "categorial", "ccg"]


def test_cycle_is_refused(grammars: Path) -> None:
    manifest = grammars / "packages" / "grammar" / "qvr.toml"
    manifest.write_text(manifest.read_text() + f"ccg = {_sibling('ccg')}\n")
    with pytest.raises(ci.CiError, match="contain a cycle"):
        ci.ordered_members(ci.member_manifests(grammars, _config(grammars)), DID)


def test_literate_rules(grammars: Path) -> None:
    config = _config(grammars)
    grammar = grammars / "packages" / "grammar"
    private = grammar / "grammar" / "examples"
    private.mkdir(parents=True)
    (private / "demo.qvr.md").write_text("# private\n")
    ci.member_manifests(grammars, config)
    (grammar / "grammar" / "extra.qvr.md").write_text("# undeclared\n")
    with pytest.raises(ci.CiError, match="present but undeclared"):
        ci.member_manifests(grammars, config)
    (grammar / "grammar" / "extra.qvr.md").unlink()
    (grammar / "grammar.qvr").write_text("")
    with pytest.raises(ci.CiError, match=r"keep its modules in \.qvr\.md"):
        ci.member_manifests(grammars, config)
    (grammar / "grammar.qvr").unlink()
    cache = grammar / ".qvr"
    cache.mkdir()
    (cache / "copy.qvr").write_text("")
    ci.member_manifests(grammars, config)


def _list_examples(member: Path, listing: str, *, quivers: str = ">=0.91") -> None:
    manifest = member / "qvr.toml"
    lines = manifest.read_text().splitlines(keepends=True)
    text = "".join(
        line for line in lines if not line.startswith(("examples =", "quivers ="))
    ).replace(
        "\n\n[dependencies]",
        f'\nexamples = {listing}\nquivers = "{quivers}"\n\n[dependencies]',
        1,
    )
    manifest.write_text(text)


def test_listed_examples_need_their_files_and_list_every_file(grammars: Path) -> None:
    config = _config(grammars)
    grammar = grammars / "packages" / "grammar"
    folder = grammar / "grammar" / "examples"
    folder.mkdir(parents=True)
    (folder / "movement.qvr.md").write_text("# Movement\n")
    (folder / "agreement.qvr.md").write_text("# Agreement\n")
    (folder / "helpers").mkdir()
    (folder / "helpers" / "shared.qvr.md").write_text("# Shared\n")
    # Without a list the files are not checked.
    ci.member_manifests(grammars, config)
    _list_examples(grammar, '["movement", "agreement"]')
    ci.member_manifests(grammars, config)
    _list_examples(grammar, '["movement", "agreement", "charts"]')
    with pytest.raises(ci.CiError, match=r"no file in .*examples: charts\.qvr\.md"):
        ci.member_manifests(grammars, config)
    _list_examples(grammar, '["movement"]')
    with pytest.raises(ci.CiError, match=r"omits examples in .*: agreement\.qvr\.md"):
        ci.member_manifests(grammars, config)
    (folder / "agreement.qvr.md").unlink()
    ci.member_manifests(grammars, config)
    (folder / "bad-name.qvr.md").write_text("# Unlistable\n")
    with pytest.raises(ci.CiError, match=r"omits examples .*bad-name\.qvr\.md"):
        ci.member_manifests(grammars, config)


def test_listed_examples_are_refused_without_the_release_that_reads_them(
    grammars: Path,
) -> None:
    grammar = grammars / "packages" / "grammar"
    _list_examples(grammar, "[]", quivers=">=0.90")
    with pytest.raises(ci.CiError, match="require Quivers 0.91.0 or later"):
        ci.member_manifests(grammars, _config(grammars))
    _list_examples(grammar, '["Not an id"]')
    with pytest.raises(ci.CiError, match="is not an example name"):
        ci.member_manifests(grammars, _config(grammars))


def test_listed_examples_need_the_examples_private_directory(grammars: Path) -> None:
    config = (grammars / ".github" / "qvr-ci.toml").read_text()
    (grammars / ".github" / "qvr-ci.toml").write_text(
        config + '\n[layout]\nprivate = "notebooks"\n'
    )
    _list_examples(grammars / "packages" / "grammar", "[]")
    with pytest.raises(ci.CiError, match=r"\[layout\]\.private is 'notebooks'"):
        ci.member_manifests(grammars, _config(grammars))


def test_links_resolve_inside_the_member_outside_code(grammars: Path) -> None:
    config = _config(grammars)
    readme = grammars / "packages" / "grammar" / "README.md"
    readme.write_text(
        "A type `Forward[Source](EEG)` is code.\n```\n[x](gone.md)\n```\n"
    )
    ci.member_manifests(grammars, config)
    readme.write_text("See [the root changelog](../../CHANGELOG.md).\n")
    (grammars / "CHANGELOG.md").write_text("# Changes\n")
    with pytest.raises(ci.CiError, match="does not resolve inside grammar"):
        ci.member_manifests(grammars, config)
    readme.write_text("See [missing](missing.qvr.md).\n")
    with pytest.raises(ci.CiError, match="does not resolve inside grammar"):
        ci.member_manifests(grammars, config)


def test_workspace_links_reach_public_pages_in_any_member_order(grammars: Path) -> None:
    grammar = grammars / "packages" / "grammar"
    ccg = grammars / "packages" / "ccg"
    (grammars / "README.md").write_text("# Grammars\n")
    (ccg / "src").mkdir()
    (ccg / "ccg.qvr.md").rename(ccg / "src/ccg.qvr.md")
    (ccg / "README.md").write_text("[CCG](src/ccg.qvr.md)\n")
    manifest = ccg / "qvr.toml"
    manifest.write_text(
        manifest.read_text().replace("[package]", '[package]\nsource = "src"')
    )
    folder = ccg / "src/ccg/examples"
    folder.mkdir(parents=True)
    demo = folder / "demo.qvr.md"
    demo.write_text("[Grammar](../../../../grammar/README.md)\n")
    (grammar / "README.md").write_text(
        "[Workspace](../../README.md)\n"
        "[CCG](../ccg/README.md)\n"
        "[Module](../ccg/src/ccg.qvr.md#overview)\n"
    )
    (grammar / "grammar.qvr.md").write_text(
        "[Example](../ccg/src/ccg/examples/demo.qvr.md)\n"
    )
    (grammar / "CHANGELOG.md").write_text("[Other member](../categorial/README.md)\n")
    assert ci.layout(grammars, _config(grammars), previous=lambda: None) == (
        "grammar",
        "categorial",
        "ccg",
    )
    demo.unlink()
    with pytest.raises(ci.CiError, match="demo.qvr.md"):
        ci.member_manifests(grammars, _config(grammars))


@pytest.mark.parametrize(
    "link",
    [
        "../ccg/qvr.toml",
        "../ccg/ccg/examples/helpers/secret.qvr.md",
        "../ccg/ccg/examples/bad-name.qvr.md",
        "../unlisted/README.md",
        "../../notes.md",
        "../../../README.md",
        "../../../grammars/packages/ccg/README.md",
        "../ccg/absent.qvr.md",
    ],
)
def test_workspace_links_cannot_leave_the_published_pages(
    grammars: Path, link: str
) -> None:
    _member(grammars, "unlisted")
    examples = grammars / "packages/ccg/ccg/examples"
    (examples / "helpers").mkdir(parents=True)
    (examples / "helpers/secret.qvr.md").write_text("# Secret\n")
    (examples / "bad-name.qvr.md").write_text("# Invalid name\n")
    (grammars / "notes.md").write_text("# Notes\n")
    (grammars.parent / "README.md").write_text("# Outside\n")
    (grammars / "packages/grammar/README.md").write_text(f"[Invalid]({link})\n")
    with pytest.raises(ci.CiError, match="does not resolve inside grammar") as error:
        ci.member_manifests(grammars, _config(grammars))
    assert link in str(error.value)


def test_a_symlink_cannot_substitute_for_a_workspace_page(grammars: Path) -> None:
    target = grammars / "packages/ccg/README.md"
    alias = grammars / "packages/ccg/alias.md"
    alias.symlink_to(target)
    (grammars / "packages/grammar/README.md").write_text("[Alias](../ccg/alias.md)\n")
    with pytest.raises(ci.CiError, match="alias.md"):
        ci.member_manifests(grammars, _config(grammars))


def test_unstable_version_is_refused(grammars: Path) -> None:
    manifest = grammars / "packages" / "grammar" / "qvr.toml"
    manifest.write_text(manifest.read_text().replace('"0.1.0"', '"0.1"', 1))
    with pytest.raises(ci.CiError, match="stable version"):
        ci.member_manifests(grammars, _config(grammars))


def test_understated_workspace_version(grammars: Path) -> None:
    """Removing a member is major; on the 0.1 line that requires 0.2.0."""
    ci_toml = grammars / ".github" / "qvr-ci.toml"

    def layout_at(version: str, before: dict[str, Version]) -> tuple[str, ...]:
        ci_toml.write_text(
            re.sub(
                r'(?m)^version = ".*"$', f'version = "{version}"', ci_toml.read_text()
            )
        )
        return ci.layout(
            grammars,
            _config(grammars),
            previous=lambda: (Version.parse("0.1.0"), before),
        )

    kept = {"grammar": Version.parse("0.1.0"), "categorial": Version.parse("0.1.0")}
    with pytest.raises(ci.CiError, match="does not follow"):
        layout_at("0.1.0", kept)
    assert layout_at("0.1.1", kept) == ("grammar", "categorial", "ccg")
    removed = {**kept, "mg": Version.parse("0.1.0")}
    with pytest.raises(ci.CiError, match="understates") as refused:
        layout_at("0.1.1", removed)
    assert "mg removed" in str(refused.value)
    assert layout_at("0.2.0", removed) == ("grammar", "categorial", "ccg")


def test_previous_workspace_release_reads_member_pins() -> None:
    repository = MemoryRepository(DID)
    repository.put_record(
        WORKSPACE_COLLECTION, "grammars", workspace_value("grammars", URL)
    )
    workspace: JsonObject = {"uri": workspace_uri(DID, "grammars"), "cid": "c"}
    for version, members in (
        ("0.1.0", {"grammar": "0.1.0"}),
        ("0.2.0", {"grammar": "0.2.0", "ccg": "0.1.0"}),
        ("0.3.0", {"grammar": "0.3.0"}),
    ):
        pins: list[JsonValue] = []
        for name, pinned in members.items():
            named = PackageName(member=name, workspace="grammars")
            release = f"at://{DID}/{COLLECTION}/{named.key()}:{pinned}"
            pins.append(
                {
                    "package": {"uri": package_uri(DID, named), "cid": "c"},
                    "release": {"uri": release, "cid": "c"},
                    "path": f"packages/{name}",
                }
            )
        repository.create_record(
            WORKSPACE_RELEASE_COLLECTION,
            f"grammars:{version}",
            {
                "$type": WORKSPACE_RELEASE_COLLECTION,
                "workspace": workspace,
                "name": "grammars",
                "version": version,
                "git": URL,
                "commit": "f" * 40,
                "members": pins,
                "createdAt": CREATED,
            },
        )

    def before(version: str) -> tuple[Version, Mapping[str, Version]] | None:
        return ci.previous_workspace_release(
            repository, "grammars", Version.parse(version)
        )

    assert before("0.3.0") == (
        Version.parse("0.2.0"),
        {"grammar": Version.parse("0.2.0"), "ccg": Version.parse("0.1.0")},
    )
    assert before("0.1.0") is None
    other = ci.previous_workspace_release(repository, "other", Version.parse("9.0.0"))
    assert other is None


# Configuration ------------------------------------------------------------


@pytest.mark.parametrize(
    ("replace", "by", "message"),
    [
        (f'publisher = "{DID}"', 'publisher = "alice.example"', "public DID"),
        ("[release]", '[release]\nworkspace = "grammars"', "unknown keys: workspace"),
        ('version = "0.1.0"', 'version = "v0.1.0"', "MAJOR.MINOR.PATCH"),
        (
            f'repository = "{SLUG}"',
            'repository = "ssh://host/x"',
            "neither a GitHub slug",
        ),
        ("[release]", "[unknown]\n[release]", "unknown tables"),
    ],
)
def test_config_rejections(grammars: Path, replace: str, by: str, message: str) -> None:
    path = grammars / ".github" / "qvr-ci.toml"
    path.write_text(path.read_text().replace(replace, by, 1))
    with pytest.raises(ci.CiError, match=message):
        ci.read_config(grammars)


def test_single_package_takes_its_version_from_the_manifest(tmp_path: Path) -> None:
    root = _member(tmp_path, "lm", "0.3.0", directory="lm")
    (root / ".github").mkdir()
    path = root / ".github" / "qvr-ci.toml"
    path.write_text(
        f'[release]\nrepository = "{SLUG}"\nbranch = "main"\npublisher = "{DID}"\n'
    )
    config = ci.read_config(root)
    assert not config.workspace
    assert config.checks.source_job == "Check literate sources ({system})"
    assert ci.layout(root, config) == ("lm",)
    path.write_text(path.read_text() + 'version = "0.3.0"\n')
    with pytest.raises(ci.CiError, match="manifest's"):
        ci.read_config(root)


def test_a_workspace_is_named_by_its_manifest(grammars: Path) -> None:
    manifest = grammars / "qvr-workspace.toml"
    text = manifest.read_text()
    assert ci.read_config(grammars).workspace == "grammars"
    members = ci.member_manifests(grammars, _config(grammars))
    assert {member.identity().render() for member in members} == {
        "grammars/grammar",
        "grammars/categorial",
        "grammars/ccg",
    }
    manifest.write_text(text.replace('name = "grammars"\n', ""))
    with pytest.raises(ci.CiError, match="names no workspace"):
        ci.read_config(grammars)
    manifest.write_text(text.replace('"grammars"', '"Grammars"'))
    with pytest.raises(ci.CiError, match="Grammars"):
        ci.read_config(grammars)


# Required jobs -------------------------------------------------------------


def _run(commit: str) -> JsonObject:
    return {
        "id": 7,
        "head_sha": commit,
        "head_branch": "main",
        "event": "push",
        "status": "completed",
        "conclusion": "success",
    }


def _jobs(config: ci.CiConfig, checks: tuple[str, ...], commit: str) -> list[JsonValue]:
    return [
        {
            "name": job,
            "head_sha": commit,
            "conclusion": "success",
            "steps": [{"name": step, "conclusion": "success"}],
        }
        for job, step in ci.required_jobs(config, checks).items()
    ]


def _identity(config: ci.CiConfig, commit: str = "f" * 40) -> ci.ReleaseIdentity:
    return ci.ReleaseIdentity(
        tag="v0.1.0", git=URL, commit=commit, version="0.1.0", settings=config.release
    )


def test_required_jobs_come_from_the_members(grammars: Path) -> None:
    config = _config(grammars)
    jobs = ci.required_jobs(config, ci.source_checks(grammars, config))
    assert jobs == {
        "Check the workspace layout": "Check the members and list them",
        **{
            f"Check {member} (ubuntu-latest)": (
                "Check the member against its path-linked siblings"
            )
            for member in ("grammar", "categorial", "ccg")
        },
    }


def test_checks_run_on_ubuntu_alone_unless_the_table_names_systems(
    grammars: Path,
) -> None:
    assert ci.DEFAULT_SYSTEMS == ("ubuntu-latest",)
    assert ci.CheckSettings().systems == ("ubuntu-latest",)
    assert _config(grammars).checks.systems == ("ubuntu-latest",)


def test_named_systems_each_require_every_source_check(grammars: Path) -> None:
    path = grammars / ".github" / "qvr-ci.toml"
    path.write_text(
        path.read_text() + '\n[checks]\nsystems = ["ubuntu-latest", "macos-15"]\n'
    )
    config = _config(grammars)
    assert config.checks.systems == ("ubuntu-latest", "macos-15")
    jobs = ci.required_jobs(config, ci.source_checks(grammars, config))
    assert set(jobs) == {
        "Check the workspace layout",
        *(
            f"Check {member} ({system})"
            for member in ("grammar", "categorial", "ccg")
            for system in ("ubuntu-latest", "macos-15")
        ),
    }


@pytest.mark.parametrize(
    "drop",
    [
        None,
        "Check ccg (ubuntu-latest)",
        "Check grammar (ubuntu-latest)",
        "Check the workspace layout",
        "step",
    ],
)
def test_release_requires_every_source_check(grammars: Path, drop: str | None) -> None:
    config = _config(grammars)
    checks = ci.source_checks(grammars, config)
    commit = "f" * 40
    jobs = _jobs(config, checks, commit)
    if drop == "step":
        first = jobs[0]
        assert isinstance(first, dict)
        first["steps"] = [{"name": "another step", "conclusion": "success"}]
    elif drop is not None:
        jobs = [
            job for job in jobs if not (isinstance(job, dict) and job["name"] == drop)
        ]
    seen: list[str] = []

    def api(path: str) -> JsonObject:
        seen.append(path)
        if path == f"repos/{SLUG}":
            return {"private": False}
        if "/workflows/check.yml/runs?" in path:
            assert f"head_sha={commit}" in path and "event=push" in path
            return {"workflow_runs": [_run(commit)]}
        assert path.startswith(f"repos/{SLUG}/actions/runs/7/jobs")
        return {"jobs": jobs}

    identity = _identity(config, commit)
    if drop is None:
        ci.require_main_ci(identity, config, checks, api)
        return
    with pytest.raises(ci.CiError, match="missing: ") as refused:
        ci.require_main_ci(identity, config, checks, api)
    if drop != "step":
        assert drop in str(refused.value)


def test_private_repository_is_refused(grammars: Path) -> None:
    config = _config(grammars)
    with pytest.raises(ci.CiError, match="public"):
        ci.require_main_ci(
            _identity(config), config, ("grammar",), lambda _: {"private": True}
        )


# Release identity ----------------------------------------------------------


@pytest.fixture
def released(grammars: Path) -> tuple[Path, str]:
    commit = commit_all(grammars, "release grammars 0.1.0", tag="v0.1.0")
    git(grammars, "update-ref", "refs/remotes/origin/main", commit)
    return grammars, commit


def _event(
    tmp_path: Path, tag: str, commit: str, **release: JsonValue
) -> dict[str, str]:
    path = tmp_path / "event.json"
    path.write_text(
        json.dumps(
            {
                "action": "published",
                "release": {
                    "tag_name": tag,
                    "draft": False,
                    "prerelease": False,
                    **release,
                },
            }
        )
    )
    return {
        "GITHUB_EVENT_PATH": str(path),
        "GITHUB_EVENT_NAME": "release",
        "GITHUB_REPOSITORY": SLUG,
        "GITHUB_REF": f"refs/tags/{tag}",
        "GITHUB_SHA": commit,
    }


def test_release_identity(released: tuple[Path, str], tmp_path: Path) -> None:
    root, commit = released
    identity = ci.release_identity(
        root, _config(root), _event(tmp_path, "v0.1.0", commit)
    )
    assert (identity.tag, identity.git, identity.commit) == ("v0.1.0", URL, commit)


@pytest.mark.parametrize(
    ("tag", "fields", "environment", "message"),
    [
        ("grammar/v0.1.0", {}, {}, "is a member tag"),
        ("v0.2.0", {}, {}, "differs from the configured version"),
        ("v0.1.0", {"draft": True}, {}, "published stable release"),
        ("v0.1.0", {"prerelease": True}, {}, "published stable release"),
        ("v0.1.0", {}, {"GITHUB_REPOSITORY": "fork/grammars"}, "release event from"),
        ("v0.1.0", {}, {"GITHUB_EVENT_NAME": "push"}, "release event from"),
        ("v0.1.0", {}, {"GITHUB_REF": "refs/heads/main"}, "published stable release"),
    ],
)
def test_release_identity_refusals(
    released: tuple[Path, str],
    tmp_path: Path,
    tag: str,
    fields: dict[str, JsonValue],
    environment: dict[str, str],
    message: str,
) -> None:
    root, commit = released
    environ = {**_event(tmp_path, tag, commit, **fields), **environment}
    with pytest.raises(ci.CiError, match=message):
        ci.release_identity(root, _config(root), environ)


def test_release_commit_must_be_on_the_branch(
    released: tuple[Path, str], tmp_path: Path
) -> None:
    root, commit = released
    (root / "NOTES.md").write_text("after\n")
    later = commit_all(root, "later")
    git(root, "tag", "-f", "v0.1.0", later)
    git(root, "update-ref", "refs/remotes/origin/main", commit)
    with pytest.raises(ci.CiError, match="is not on main"):
        ci.release_identity(root, _config(root), _event(tmp_path, "v0.1.0", later))
    with pytest.raises(ci.CiError, match="name one commit"):
        ci.release_identity(root, _config(root), _event(tmp_path, "v0.1.0", commit))


# Source staging with bootstrap pins ----------------------------------------


def _pinned_repository(tmp_path: Path) -> tuple[str, str]:
    """A repository holding a workspace of pinned packages, ``logic`` and ``worlds``."""
    root = tmp_path / "upstream"
    _member(root, "logic", "0.2.0")
    _member(root, "worlds", "1.4.0", {"logic": '"0.2.0"'})
    commit = commit_all(root, "upstream")
    return root.resolve().as_uri(), commit


def _add_pins(root: Path, url: str, commit: str, pins: Mapping[str, str]) -> None:
    path = root / ".github" / "qvr-ci.toml"
    text = path.read_text()
    for name, directory in pins.items():
        text += (
            f'\n[bootstrap.{name}]\nrepository = "{url}"\ncommit = "{commit}"\n'
            f'path = "{directory}"\n'
        )
    path.write_text(text)


def test_stage_links_siblings_and_path_qualified_pins(
    grammars: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, commit = _pinned_repository(tmp_path)
    manifest = grammars / "packages" / "grammar" / "qvr.toml"
    manifest.write_text(manifest.read_text() + 'worlds = "1.2.0"\n')
    _add_pins(
        grammars, url, commit, {"logic": "packages/logic", "worlds": "packages/worlds"}
    )
    fetched: list[tuple[str, str]] = []
    fetch = ci._fetch_pin

    def counting(pin_url: str, pin_commit: str, directory: Path) -> None:
        fetched.append((pin_url, pin_commit))
        fetch(pin_url, pin_commit, directory)

    monkeypatch.setattr(ci, "_fetch_pin", counting)
    stage = tmp_path / "stage"
    stage.mkdir()
    packages = ci.stage_sources(grammars, _config(grammars), stage)
    assert fetched == [(url, commit)]
    assert set(packages) == {"grammar", "categorial", "ccg", "logic", "worlds"}
    staged = (packages["ccg"] / "qvr.toml").read_text()
    assert 'grammar = {path = "../grammar"}' in staged
    assert 'categorial = {path = "../categorial"}' in staged
    checkout = (stage / "pins" / "0").resolve()
    for dependent, pinned in (("grammar", "worlds"), ("worlds", "logic")):
        revision = git(checkout, "rev-parse", pinned)
        assert (packages[dependent] / "qvr.toml").read_text().count(
            f'{pinned} = {{git = "{checkout.as_uri()}", rev = "{revision}"}}'
        ) == 1
    assert not (stage / "source" / ".git").exists()


def test_bootstrap_path_naming_another_package(grammars: Path, tmp_path: Path) -> None:
    url, commit = _pinned_repository(tmp_path)
    manifest = grammars / "packages" / "grammar" / "qvr.toml"
    manifest.write_text(manifest.read_text() + 'logic = "0.2.0"\n')
    _add_pins(grammars, url, commit, {"logic": "packages/worlds"})
    stage = tmp_path / "stage"
    stage.mkdir()
    with pytest.raises(ci.CiError, match="names another package"):
        ci.stage_sources(grammars, _config(grammars), stage)


def test_unused_and_missing_pins(grammars: Path, tmp_path: Path) -> None:
    url, commit = _pinned_repository(tmp_path)
    _add_pins(grammars, url, commit, {"logic": "packages/logic"})
    stage = tmp_path / "stage"
    stage.mkdir()
    with pytest.raises(ci.CiError, match="unused bootstrap pins: logic"):
        ci.stage_sources(grammars, _config(grammars), stage)
    manifest = grammars / "packages" / "grammar" / "qvr.toml"
    manifest.write_text(manifest.read_text() + 'worlds = "1.2.0"\n')
    second = tmp_path / "second"
    second.mkdir()
    with pytest.raises(ci.CiError, match="neither a package of this repository"):
        ci.stage_sources(grammars, _config(grammars), second)


def test_pin_minimum_must_be_satisfied(grammars: Path, tmp_path: Path) -> None:
    url, commit = _pinned_repository(tmp_path)
    manifest = grammars / "packages" / "grammar" / "qvr.toml"
    manifest.write_text(manifest.read_text() + 'logic = "0.3.0"\n')
    _add_pins(grammars, url, commit, {"logic": "packages/logic"})
    stage = tmp_path / "stage"
    stage.mkdir()
    with pytest.raises(ci.CiError, match="pinned version 0.2.0 does not satisfy"):
        ci.stage_sources(grammars, _config(grammars), stage)


def test_source_runs_the_package_procedure(
    grammars: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (grammars / "packages" / "ccg" / "checks").mkdir()
    path = grammars / ".github" / "qvr-ci.toml"
    path.write_text(
        path.read_text() + '\n[source]\nenvironment = { HF_HUB_OFFLINE = "1" }\n'
    )
    calls: list[tuple[tuple[str, ...], str, str | None, str | None]] = []

    def record(
        arguments: list[str], cwd: Path, env: Mapping[str, str] | None = None
    ) -> None:
        assert (env or {})[ci.SOURCE_ROOT_VARIABLE] == str(grammars.resolve())
        shown = (
            tuple(arguments[3:])
            if arguments[1:3] == ["-m", "quivers.cli"]
            else tuple(arguments[1:])
        )
        calls.append(
            (
                shown,
                cwd.name,
                (env or {}).get("GIT_ALLOW_PROTOCOL"),
                (env or {}).get("HF_HUB_OFFLINE"),
            )
        )

    monkeypatch.setattr(ci, "run_command", record)
    stage = tmp_path / "stage"
    stage.mkdir()
    assert ci.source(grammars, _config(grammars), "ccg", stage=stage) == ("ccg",)
    assert calls == [
        (("lock", "--package", "."), "ccg", None, "1"),
        (("fetch", "--package", "."), "ccg", None, "1"),
        (("build", "--offline", "--package", "."), "ccg", "", "1"),
        (("test", "--no-cache", "ccg.qvr.md"), "ccg", "", "1"),
        (("-m", "pytest", "-q", "checks"), "ccg", "", "1"),
    ]
    with pytest.raises(ci.CiError, match="not a source check"):
        ci.source(grammars, _config(grammars), "ccg; rm -rf /")
    with pytest.raises(ci.CiError, match="not a source check"):
        ci.source(grammars, _config(grammars), "mg")


# A source check divided among jobs -----------------------------------------


def _parts(*tests: int) -> tuple[ci.CheckPart, ...]:
    return tuple(
        ci.CheckPart(path=f"part{index}", tests=count)
        for index, count in enumerate(tests)
    )


@pytest.fixture
def divided(grammars: Path) -> Path:
    """The workspace, committed, with a member of four modules and checks."""
    package = grammars / "packages" / "ccg"
    for name, count in (("many", 5), ("some", 2), ("none", 0)):
        declared = "".join(
            f'\ntest "case {index}" =\n    expect 1.0 == 1.0 exactly\n'
            for index in range(count)
        )
        (package / "ccg" / f"{name}.qvr.md").write_text(
            f"# {name}\n\n```qvr\nexport define unit() : Real !{{}} =\n"
            f"    return 1.0\n{declared}```\n"
        )
    manifest = package / "qvr.toml"
    manifest.write_text(
        manifest.read_text().replace(
            'modules = ["ccg"]',
            'modules = ["ccg", "ccg.many", "ccg.none", "ccg.some"]',
        )
    )
    (package / "checks").mkdir()
    (package / "checks" / "test_ccg.py").write_text(
        "def test_one():\n    pass\n\n\nclass TestMore:\n"
        "    def test_two(self):\n        pass\n\n\ndef helper():\n    pass\n"
    )
    commit_all(grammars, "grammars")
    return grammars


@pytest.fixture
def tested(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What the test commands were given; no command runs."""
    given: list[str] = []

    def record(
        arguments: list[str], cwd: Path, env: Mapping[str, str] | None = None
    ) -> None:
        if arguments[2:5] == ["quivers.cli", "test", "--no-cache"]:
            assert arguments[5:]
            given.extend(arguments[5:])
        elif arguments[2:4] == ["pytest", "-q"]:
            given.extend(arguments[4:])

    monkeypatch.setattr(ci, "run_command", record)
    return given


@pytest.mark.parametrize("count", [1, 2, 5, 9])
def test_shares_together_test_what_the_undivided_check_tests(
    divided: Path, tested: list[str], count: int
) -> None:
    config = _config(divided)
    ci.source(divided, config, "ccg")
    whole = sorted(tested)
    assert whole == [
        "ccg.qvr.md",
        "ccg/many.qvr.md",
        "ccg/none.qvr.md",
        "ccg/some.qvr.md",
        "checks",
    ]
    tested.clear()
    for number in range(1, count + 1):
        ci.source(divided, config, "ccg", share=ci.Share(number=number, count=count))
    assert sorted(tested) == whole


def test_parts_state_the_tests_they_declare(divided: Path) -> None:
    parts = ci.check_parts(divided / "packages" / "ccg")
    assert {part.path: part.tests for part in parts} == {
        "ccg.qvr.md": 0,
        "ccg/many.qvr.md": 5,
        "ccg/none.qvr.md": 0,
        "ccg/some.qvr.md": 2,
        "checks": 2,
    }


def test_shares_are_balanced_by_declared_tests() -> None:
    parts = _parts(1, 9, 1, 8, 1, 0)
    shares = [
        ci.parts_of_share(parts, ci.Share(number=number, count=2)) for number in (1, 2)
    ]
    assert [sum(part.tests for part in share) for share in shares] == [10, 10]
    assert [[part.path for part in share] for share in shares] == [
        [part.path for part in parts if part in share] for share in shares
    ]


@pytest.mark.parametrize(
    ("tests", "count"),
    [
        ((), 1),
        ((0, 0, 0), 1),
        ((12,), 1),
        ((13,), 1),
        ((12, 1), 2),
        ((30, 0, 0, 0), 3),
        ((200, 0), 2),
    ],
)
def test_the_number_of_shares_leaves_none_empty(
    tests: tuple[int, ...], count: int
) -> None:
    parts = _parts(*tests)
    assert ci.share_count(parts) == count
    if parts:
        assert all(
            ci.parts_of_share(parts, ci.Share(number=number, count=count))
            for number in range(1, count + 1)
        )


@pytest.mark.parametrize("text", ["0/3", "4/3", "1/0", "-1/3", "1", "1/3/5", "a/b", ""])
def test_a_share_out_of_range_is_refused(text: str) -> None:
    with pytest.raises(ci.CiError, match="is not a share"):
        ci.parse_share(text)


def test_a_prepared_directory_is_of_one_commit_member_and_version(
    divided: Path, tmp_path: Path, tested: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(divided)
    directory = tmp_path / "prepared"
    assert ci.prepare_source(divided, config, "ccg", directory) == ("1/1",)
    assert tested == []
    whole = ci.check_prepared(divided, config, "ccg", directory)
    assert sorted(tested) == sorted(whole) and len(whole) == 5
    tested.clear()

    with pytest.raises(ci.CiError, match="is not an empty directory"):
        ci.prepare_source(divided, config, "ccg", directory)
    with pytest.raises(ci.CiError, match="for the member ccg, and .* of grammar"):
        ci.check_prepared(divided, config, "grammar", directory)
    with monkeypatch.context() as patch:
        patch.setattr(ci, "__version__", "0.0.1")
        with pytest.raises(ci.CiError, match="for the Quivers version .* of 0.0.1"):
            ci.check_prepared(divided, config, "ccg", directory)
    readme = divided / "packages" / "ccg" / "README.md"
    readme.write_text("changed\n")
    with pytest.raises(ci.CiError, match="tracked files differ"):
        ci.check_prepared(divided, config, "ccg", directory)
    with pytest.raises(ci.CiError, match="tracked files differ"):
        ci.prepare_source(divided, config, "ccg", tmp_path / "second")
    commit_all(divided, "later")
    with pytest.raises(ci.CiError, match="was prepared for the commit"):
        ci.check_prepared(divided, config, "ccg", directory)
    with pytest.raises(ci.CiError, match="inside the repository"):
        ci.prepare_source(divided, config, "ccg", divided / "prepared")
    assert tested == []


def test_an_unfinished_preparation_is_refused(
    divided: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(
        arguments: list[str], cwd: Path, env: Mapping[str, str] | None = None
    ) -> None:
        if "build" in arguments:
            raise ci.CiError("the build failed")

    monkeypatch.setattr(ci, "run_command", fail)
    config = _config(divided)
    with pytest.raises(ci.CiError, match="the build failed"):
        ci.prepare_source(divided, config, "ccg", tmp_path / "prepared")
    with pytest.raises(ci.CiError, match="did not finish"):
        ci.check_prepared(divided, config, "ccg", tmp_path / "prepared")


def test_the_divided_check_on_the_command_line(
    divided: Path,
    tmp_path: Path,
    tested: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(ci, "TESTS_PER_SHARE", 4)
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    directory = str(tmp_path / "prepared")
    command = ["ci", "source", "--root", str(divided)]
    member = [*command, "--member", "ccg"]
    assert main([*member, "--prepare", directory]) == 0
    assert output.read_text() == 'shares=["1/3", "2/3", "3/3"]\n'
    assert capsys.readouterr().out.splitlines()[-1] == '["1/3", "2/3", "3/3"]'
    for share in json.loads(output.read_text().removeprefix("shares=")):
        assert main([*member, "--prepared", directory, "--share", share]) == 0
    assert len(tested) == len(set(tested)) == 5
    tested.clear()

    assert main([*member, "--share", "4/3"]) == 1
    assert main([*command, "--share", "1/3"]) == 2
    assert main(["ci", "layout", "--root", str(divided), "--prepare", directory]) == 2
    assert main([*member, "--prepare", directory, "--prepared", directory]) == 2
    assert main([*member, "--prepare", directory, "--share", "1/3"]) == 2
    assert tested == []


def test_a_release_accepts_the_result_job_of_a_called_workflow(grammars: Path) -> None:
    path = grammars / ".github" / "qvr-ci.toml"
    path.write_text(
        path.read_text() + "\n[checks]\n"
        'source_job = "Check {member} ({system}) / Result"\n'
        'source_step = "Require every share"\n'
    )
    config = _config(grammars)
    checks = ci.source_checks(grammars, config)
    commit = "f" * 40
    jobs = _jobs(config, checks, commit)

    def api(path: str) -> JsonObject:
        if path == f"repos/{SLUG}":
            return {"private": False}
        if "/workflows/" in path:
            return {"workflow_runs": [_run(commit)]}
        return {"jobs": jobs}

    identity = _identity(config, commit)
    ci.require_main_ci(identity, config, checks, api)
    for job in jobs:
        assert isinstance(job, dict)
        if job["name"] == "Check ccg (ubuntu-latest) / Result":
            job["name"] = "Check ccg (ubuntu-latest) / Share 1/2"
    with pytest.raises(ci.CiError, match=r"missing: Check ccg \(ubuntu-latest\) / Res"):
        ci.require_main_ci(identity, config, checks, api)


# A package at the workspace root -------------------------------------------


def _root_package(root: Path, *, extra: str = "") -> None:
    """Make the workspace root a package, ``examples``, checked from source."""
    (root / "examples").mkdir()
    (root / "examples" / "study.qvr.md").write_text("# study\n", encoding="utf-8")
    (root / "checks").mkdir()
    (root / "qvr.toml").write_text(
        '[package]\nname = "examples"\nversion = "0.1.0"\n'
        'modules = ["examples.study"]\n' + extra,
        encoding="utf-8",
    )
    path = root / ".github" / "qvr-ci.toml"
    path.write_text(path.read_text() + '\n[source]\npackages = ["."]\n')


def test_root_package_is_a_source_check_never_published(grammars: Path) -> None:
    _root_package(grammars)
    config = _config(grammars)
    checks = ci.source_checks(grammars, config)
    assert checks == ("grammar", "categorial", "ccg", "examples")
    assert [member.name for member in ci.member_manifests(grammars, config)] == [
        "grammar",
        "categorial",
        "ccg",
    ]
    jobs = ci.required_jobs(config, checks)
    assert jobs["Check examples (ubuntu-latest)"] == (
        "Check the member against its path-linked siblings"
    )


def test_root_package_owns_only_its_module_files(grammars: Path) -> None:
    _root_package(grammars)
    (grammars / "examples" / ".qvr").mkdir()
    (grammars / "examples" / ".qvr" / "cached.qvr.md").write_text("# cached\n")
    assert ci.package_modules(grammars) == (Path("examples/study.qvr.md"),)
    assert ci.package_modules(grammars / "packages" / "ccg") == (Path("ccg.qvr.md"),)


def test_unchecked_nested_package_is_refused(grammars: Path) -> None:
    _root_package(grammars)
    nested = _member(grammars, "proof_ports", directory="examples/proof_ports")
    (grammars / "examples" / "data").mkdir()
    (grammars / "examples" / "data" / "qvr.toml").write_text(
        '[package]\nname = "data"\nversion = "0.1.0"\nmodules = []\n'
    )
    config = _config(grammars)
    with pytest.raises(ci.CiError, match="no source check runs: examples/proof_ports;"):
        ci.source_checks(grammars, config)
    path = grammars / ".github" / "qvr-ci.toml"
    path.write_text(
        path.read_text().replace(
            'packages = ["."]', 'packages = [".", "examples/proof_ports"]'
        )
    )
    assert ci.source_checks(grammars, _config(grammars))[-2:] == (
        "examples",
        "proof_ports",
    )
    assert ci.package_modules(grammars) == (Path("examples/study.qvr.md"),)
    assert ci.package_modules(nested) == (Path("proof_ports.qvr.md"),)


def test_root_package_rejections(grammars: Path, tmp_path: Path) -> None:
    _root_package(grammars)
    manifest = grammars / "qvr.toml"
    manifest.write_text(manifest.read_text() + "colour = 1\n")
    with pytest.raises(ci.CiError, match="colour"):
        ci.source_checks(grammars, _config(grammars))
    single = _member(tmp_path, "lm", directory="lm")
    (single / ".github").mkdir()
    (single / ".github" / "qvr-ci.toml").write_text(
        f'[release]\nrepository = "{SLUG}"\nbranch = "main"\npublisher = "{DID}"\n'
        '\n[source]\npackages = ["."]\n'
    )
    with pytest.raises(ci.CiError, match="package lm is already a source check"):
        ci.source_checks(single, ci.read_config(single))


def test_root_package_is_locked_as_itself(
    grammars: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _root_package(grammars)
    calls: list[tuple[tuple[str, ...], Path, dict[str, str]]] = []

    def record(
        arguments: list[str], cwd: Path, env: Mapping[str, str] | None = None
    ) -> None:
        calls.append(
            (tuple(arguments[3:]), cwd, json.loads((env or {})[ci.PACKAGES_VARIABLE]))
        )

    monkeypatch.setattr(ci, "run_command", record)
    stage = tmp_path / "stage"
    stage.mkdir()
    assert ci.source(grammars, _config(grammars), "examples", stage=stage) == (
        "examples",
    )
    staged = (stage / "source").resolve()
    assert [arguments for arguments, _, _ in calls] == [
        ("lock", "--package", "."),
        ("fetch", "--package", "."),
        ("build", "--offline", "--package", "."),
        ("test", "--no-cache", "examples/study.qvr.md"),
        ("-q", "checks"),
    ]
    assert {cwd for _, cwd, _ in calls} == {staged}
    assert calls[0][2] == {
        "examples": str(staged),
        **{
            name: str(staged / "packages" / name)
            for name in ("grammar", "categorial", "ccg")
        },
    }


# The surface a pin is read at ------------------------------------------------

EARLIER = "v0.97.0"

PAIRS = """export family Pair : Type
    constructor Both : Real * Real -> Pair

export define total(p : Pair) : Real !{} =
    case p motive => Real
        Both(x, y) =>
            return x + y
"""
"""A module whose constructor states its arity with a product, as `EARLIER` reads it."""

PAIRS_NOW = PAIRS.replace("Real * Real", "Real, Real")

WRAP = """import pairs as P

export family Wrapped : Type
    constructor Wrap : P.Pair * Real -> Wrapped

export define unwrap(w : Wrapped) : Real !{} =
    case w motive => Real
        Wrap(p, z) =>
            let t <- P.total(p)
            return t + z
"""

APP = """import pairs as P
import wrap as W

export define main() : Real !{} =
    let t <- W.unwrap(W.Wrap(P.Both(1.0, 2.0), 4.0))
    return t
"""


def _module(
    root: Path,
    name: str,
    source: str,
    dependencies: Mapping[str, str] | None = None,
    *,
    quivers: str = ">=0.97",
    directory: str = "",
) -> Path:
    """A member with one literate module, valid from the release ``quivers`` names."""
    path = _member(root, name, "1.0.0", dependencies, directory=directory)
    (path / f"{name}.qvr.md").write_text(f"# {name}\n\n```qvr\n{source}```\n")
    manifest = path / "qvr.toml"
    manifest.write_text(
        manifest.read_text().replace(
            "modules =", f'quivers = "{quivers}"\nmodules =', 1
        )
    )
    return path


def _locked(directory: Path) -> dict[str, LockedPackage]:
    locked = read_lockfile(directory)
    assert locked is not None
    return {package.name: package for package in locked.packages}


@pytest.fixture
def user_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A private store of migrated copies, for this process and its children."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "user-cache"))
    return tmp_path / "user-cache" / "quivers" / "surfaces"


def _application(
    tmp_path: Path, dependencies: Mapping[str, str], source: str = APP
) -> Path:
    """A workspace whose one member, ``app``, has these dependencies."""
    root = _workspace(tmp_path / "grammars", {"app": {}})
    _module(root, "app", source, dependencies)
    return root


def test_a_pin_is_locked_and_checked_as_the_same_package_fetched_by_git(
    tmp_path: Path, user_cache: Path
) -> None:
    """Pins written at an earlier surface, one importing the other, go through the
    whole source check, and its lock states what a git dependency's states."""
    upstream = tmp_path / "upstream"
    _module(upstream, "pairs", PAIRS)
    _module(upstream, "wrap", WRAP, {"pairs": '"1.0.0"'})
    commit = commit_all(upstream, "upstream")
    root = _application(tmp_path, {"pairs": '"1.0.0"', "wrap": '"1.0.0"'})
    _add_pins(
        root,
        upstream.resolve().as_uri(),
        commit,
        {"pairs": "packages/pairs", "wrap": "packages/wrap"},
    )
    stage = tmp_path / "stage"
    stage.mkdir()
    assert ci.source(root, _config(root), stage=stage) == ("app",)
    staged = _locked(stage / "source" / "packages" / "app")

    links: dict[str, str] = {}
    for name, source in (("pairs", PAIRS), ("wrap", WRAP)):
        alone = _module(
            tmp_path, name, source, dict(links) or None, directory=f"alone/{name}"
        )
        revision = commit_all(alone, name)
        links[name] = f'{{ git = "{alone.resolve().as_uri()}", rev = "{revision}" }}'
    consumer = _module(tmp_path, "app", APP, links, directory="consumer")
    Workspace(consumer).lock()
    fetched = _locked(consumer)

    for name in ("pairs", "wrap"):
        assert (staged[name].language, staged[name].surface) == (
            EARLIER,
            running_surface(),
        )
        # Where the package was fetched from is all the two locks differ in.
        place = {"location": "", "commit": "", "revision": ""}
        assert staged[name].with_(**place) == fetched[name].with_(**place)
    held = (stage / "pins" / "0" / "packages" / "pairs" / "pairs.qvr.md").read_text()
    assert PAIRS in held


def test_a_prepared_directory_is_tested_on_another_machine(
    tmp_path: Path, user_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The directory is moved, the pinned repository and the first machine's
    caches and signing key are gone, and the shares still run from the lock."""
    upstream = tmp_path / "upstream"
    _module(upstream, "pairs", PAIRS)
    commit = commit_all(upstream, "upstream")
    root = _application(
        tmp_path,
        {"pairs": '"1.0.0"'},
        "import pairs as P\n\nexport define main() : Real !{} =\n"
        "    let t <- P.total(P.Both(1.0, 2.0))\n    return t\n\n"
        'test "sum" =\n    expect main() == 3.0 exactly\n',
    )
    _add_pins(root, upstream.resolve().as_uri(), commit, {"pairs": "packages/pairs"})
    checks = root / "packages" / "app" / "checks"
    checks.mkdir()
    (checks / "test_app.py").write_text(
        "import json\nimport os\nimport subprocess\nimport sys\n"
        "from pathlib import Path\n\n\n"
        "def test_the_packages_are_here():\n"
        '    packages = json.loads(os.environ["QVR_CI_PACKAGES"])\n'
        '    assert Path(packages["app"]) == Path.cwd()\n'
        '    assert Path(packages["pairs"], "qvr.toml").is_file()\n'
        "    roots = [part for path in packages.values() for part in"
        ' ("--root", path)]\n'
        '    command = [sys.executable, "-m", "quivers.cli", "run", "--json"]\n'
        '    ran = subprocess.run([*command, *roots, "app.qvr.md", "main"],\n'
        "                         capture_output=True, text=True)\n"
        "    assert ran.returncode == 0, ran.stdout + ran.stderr\n"
        '    assert json.loads(ran.stdout)["value"] == 3.0\n'
        '    source = Path(os.environ["QVR_CI_SOURCE_ROOT"])\n'
        '    assert (source / "qvr-workspace.toml").is_file()\n'
    )
    commit_all(root, "app")
    config = _config(root)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "first-configuration"))
    ci.prepare_source(root, config, "app", tmp_path / "prepared")
    lock = Path("source") / "packages" / "app" / "qvr.lock"
    locked = (tmp_path / "prepared" / lock).read_bytes()
    assert _locked((tmp_path / "prepared" / lock).parent)["pairs"].language == EARLIER
    assert not user_cache.exists()

    moved = tmp_path / "elsewhere" / "prepared"
    moved.parent.mkdir()
    (tmp_path / "prepared").rename(moved)
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "--quiet", str(root), str(clone))
    for gone in (upstream, root, tmp_path / "first-configuration"):
        shutil.rmtree(gone)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "second-configuration"))
    ran = [
        ci.check_prepared(clone, config, "app", moved, ci.Share(number=number, count=2))
        for number in (1, 2)
    ]
    assert sorted(ran) == [("app.qvr.md",), ("checks",)]
    assert (moved / lock).read_bytes() == locked
    assert not user_cache.exists()


def test_a_check_finds_a_pin_where_its_build_reads_it(
    tmp_path: Path, user_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`QVR_CI_PACKAGES` names the directory that the member's own build reads
    each pin from, whether or not the pin is migrated, and the staged directory
    of a sibling."""
    upstream = tmp_path / "upstream"
    _module(upstream, "pairs", PAIRS)
    _module(upstream, "wrap", WRAP, {"pairs": '"1.0.0"'})
    current = _module(
        upstream, "units", "export define one() : Real !{} =\n    return 1.0\n"
    )
    manifest = current / "qvr.toml"
    manifest.write_text(
        manifest.read_text().replace(
            "modules =", f'language = "{running_surface()}"\nmodules =', 1
        )
    )
    commit = commit_all(upstream, "upstream")
    names = ("pairs", "wrap", "units")
    root = _application(tmp_path, {name: '"1.0.0"' for name in names})
    _add_pins(
        root,
        upstream.resolve().as_uri(),
        commit,
        {name: f"packages/{name}" for name in names},
    )
    given: list[dict[str, str]] = []
    run = ci.run_command

    def record(
        arguments: list[str], cwd: Path, env: Mapping[str, str] | None = None
    ) -> None:
        if ci.PACKAGES_VARIABLE in (env or {}):
            given.append(json.loads((env or {})[ci.PACKAGES_VARIABLE]))
        else:
            run(arguments, cwd, env)

    monkeypatch.setattr(ci, "run_command", record)
    stage = tmp_path / "stage"
    stage.mkdir()
    ci.source(root, _config(root), stage=stage)
    assert len(given) == 4 and all(packages == given[0] for packages in given)
    found = {name: Path(directory) for name, directory in given[0].items()}
    app = (stage / "source" / "packages" / "app").resolve()
    assert found.pop("app") == app
    assert set(found) == set(names)

    copies = set(user_cache.glob("*/tree"))
    workspace = Workspace(app)
    build = workspace.resolve()
    for name in ("pairs", "wrap"):
        package = build.package(name)
        assert package is not None
        assert found[name] == Path(workspace.read_package(package, build).directory)
    assert copies == {found["pairs"], found["wrap"]}
    assert set(user_cache.glob("*/tree")) == copies
    assert "Real, Real" in (found["pairs"] / "pairs.qvr.md").read_text()
    assert (found["units"] / "units.qvr.md").read_bytes() == (
        current / "units.qvr.md"
    ).read_bytes()


@pytest.mark.parametrize(
    ("source", "quivers", "message"),
    [
        (PAIRS, "<1", "does not say which QVR surface it is written at"),
        ("export define one( : Real\n", ">=0.97", "does not parse there"),
    ],
)
def test_a_pin_that_a_build_refuses_is_refused_before_the_check(
    tmp_path: Path,
    user_cache: Path,
    capfd: pytest.CaptureFixture[str],
    source: str,
    quivers: str,
    message: str,
) -> None:
    """The refusal is the one that `qvr lock` gives, of each pin the repository
    reaches, also when the member under test does not."""
    upstream = tmp_path / "upstream"
    _module(upstream, "pairs", source, quivers=quivers)
    commit = commit_all(upstream, "upstream")
    root = _application(
        tmp_path, {}, "export define main() : Real !{} =\n    return 1.0\n"
    )
    _module(root, "other", APP, {"pairs": '"1.0.0"'})
    (root / "qvr-workspace.toml").write_text(
        '[workspace]\nname = "grammars"\nmembers = ["packages/app", "packages/other"]\n'
    )
    _add_pins(root, upstream.resolve().as_uri(), commit, {"pairs": "packages/pairs"})
    stage = tmp_path / "stage"
    stage.mkdir()
    with pytest.raises(ci.CiError, match="_pin_reads"):
        ci.source(root, _config(root), "app", stage=stage)
    printed = capfd.readouterr().err
    assert message in printed and "Traceback" not in printed
    other = Workspace(stage / "source" / "packages" / "other")
    with pytest.raises(SurfaceError, match=message) as refused:
        other.lock()
    assert message in str(refused.value)
    assert not (stage / "source" / "packages" / "app" / "qvr.lock").exists()


def test_a_sibling_at_an_earlier_surface_is_read_as_written(
    tmp_path: Path, user_cache: Path
) -> None:
    linked = {name: _sibling(name, "1.0.0") for name in ("pairs", "wrap")}
    root = _application(tmp_path, linked)
    sibling = _module(root, "pairs", PAIRS)
    _module(root, "wrap", WRAP, {"pairs": linked["pairs"]})
    (root / "qvr-workspace.toml").write_text(
        '[workspace]\nname = "grammars"\n'
        'members = ["packages/pairs", "packages/wrap", "packages/app"]\n'
    )
    stage = tmp_path / "stage"
    stage.mkdir()
    packages = ci.stage_sources(root, _config(root), stage)
    with pytest.raises(ValueError, match="branch 'Both' binds 2 fields; expected 1"):
        Workspace(packages["app"]).lock()
    module = "pairs.qvr.md"
    assert (packages["pairs"] / module).read_bytes() == (sibling / module).read_bytes()
    assert not user_cache.exists()


def test_a_pin_at_the_running_surface_is_read_unchanged(
    tmp_path: Path, user_cache: Path
) -> None:
    upstream = tmp_path / "upstream"
    pairs = _module(upstream, "pairs", PAIRS_NOW)
    manifest = pairs / "qvr.toml"
    manifest.write_text(
        manifest.read_text().replace(
            "modules =", f'language = "{running_surface()}"\nmodules =', 1
        )
    )
    script = pairs / "run.sh"
    script.write_bytes(b"#!/bin/sh\r\nexit 0\n")
    script.chmod(0o755)
    commit = commit_all(upstream, "upstream")
    root = _application(
        tmp_path,
        {"pairs": '"1.0.0"'},
        "import pairs as P\n\nexport define main() : Real !{} =\n"
        "    let t <- P.total(P.Both(1.0, 2.0))\n    return t\n",
    )
    _add_pins(root, upstream.resolve().as_uri(), commit, {"pairs": "packages/pairs"})
    stage = tmp_path / "stage"
    stage.mkdir()
    packages = ci.stage_sources(root, _config(root), stage)
    workspace = Workspace(packages["app"])
    workspace.lock()
    pinned = _locked(packages["app"])["pairs"]
    assert (pinned.language, pinned.surface) == (running_surface(), "")
    assert not user_cache.exists()

    build = workspace.resolve()
    package = build.package("pairs")
    assert package is not None
    read = Path(workspace.read_package(package, build).directory)
    assert (read / "pairs.qvr.md").read_bytes() == (pairs / "pairs.qvr.md").read_bytes()

    def files(directory: Path, tree: str) -> set[str]:
        listed = git(directory, "ls-tree", "-r", tree).splitlines()
        return {line for line in listed if not line.endswith("\tqvr.toml")}

    authored = files(upstream, f"{commit}:packages/pairs")
    assert any(line.startswith("100755") for line in authored)
    assert files(stage / "pins" / "0", pinned.commit) == authored


def test_a_pinned_repository_that_is_a_workspace_member_of_itself(
    grammars: Path, tmp_path: Path
) -> None:
    """The staged commit of a package at its repository's top has the relinked
    manifest and a workspace manifest that asks for no published workspace."""
    url, commit = _pinned_workspace_repository(tmp_path)
    study = tmp_path / "study"
    _member(study, "study", directory=".")
    (study / "qvr-workspace.toml").write_text(
        '[workspace]\nname = "study"\nmembers = ["."]\n' + _requirement()
    )
    study_commit = commit_all(study, "study")
    manifest = grammars / "packages" / "grammar" / "qvr.toml"
    manifest.write_text(
        manifest.read_text()
        + f"study = {_sibling('study', publisher=OTHER, workspace='study')}\n"
    )
    _pin_workspace(grammars, url, commit)
    _add_pins(grammars, study.resolve().as_uri(), study_commit, {"study": "."})
    stage = tmp_path / "stage"
    stage.mkdir()
    packages = ci.stage_sources(grammars, _config(grammars), stage)
    build = Workspace(packages["grammar"]).resolve()
    assert build.workspaces == ()
    assert build.dependencies_of("grammar") == ("std", "study")
    assert build.dependencies_of("study") == ("clocks", "observation", "std")
    assert {
        package.name: package.source
        for package in build.packages
        if package.name != "std"
    } == {"clocks": "git", "observation": "git", "study": "git"}


@pytest.mark.parametrize(
    ("dependency", "message"),
    [
        (
            "grammar",
            r"logic, which \[bootstrap.logic\] pins, depends on grammar, a package "
            "this repository holds; pin a release of logic that does not depend on "
            "this repository's workspace",
        ),
        ("worlds", "the pinned packages depend on each other: .*logic"),
    ],
)
def test_a_pin_depends_only_on_pins_that_do_not_depend_on_it(
    grammars: Path, tmp_path: Path, dependency: str, message: str
) -> None:
    upstream = tmp_path / "upstream"
    declared = _sibling("grammar") if dependency == "grammar" else '"0.1.0"'
    _member(upstream, "logic", "0.2.0", {dependency: declared})
    _member(upstream, "worlds", "0.1.0", {"logic": '"0.2.0"'})
    commit = commit_all(upstream, "upstream")
    manifest = grammars / "packages" / "ccg" / "qvr.toml"
    manifest.write_text(manifest.read_text() + 'worlds = "0.1.0"\n')
    _add_pins(
        grammars,
        upstream.resolve().as_uri(),
        commit,
        {"logic": "packages/logic", "worlds": "packages/worlds"},
    )
    stage = tmp_path / "stage"
    stage.mkdir()
    with pytest.raises(ci.CiError, match=message):
        ci.stage_sources(grammars, _config(grammars), stage)


# Workspace pins ------------------------------------------------------------


def _pinned_workspace_repository(
    tmp_path: Path,
    *,
    name: str = "timeseries",
    version: str = "0.2.0",
    extra: str = "",
) -> tuple[str, str]:
    """A workspace repository ``qvr ci`` checks: ``clocks`` and ``observation``."""
    root = tmp_path / f"upstream-{name}"
    _member(root, "clocks", "0.3.0")
    _member(
        root,
        "observation",
        "0.1.0",
        {"clocks": _sibling("clocks", "0.3.0", OTHER, workspace=name)},
    )
    (root / "qvr-workspace.toml").write_text(
        f'[workspace]\nname = "{name}"\n'
        'members = ["packages/clocks", "packages/observation"]\n' + extra
    )
    (root / ".github").mkdir()
    (root / ".github" / "qvr-ci.toml").write_text(
        f'[release]\nrepository = "example/{name}"\nbranch = "main"\n'
        f'publisher = "{OTHER}"\nhandle = "timeseries.example"\n'
        f'version = "{version}"\n'
    )
    commit = commit_all(root, "upstream workspace")
    return root.resolve().as_uri(), commit


def _pin_workspace(root: Path, url: str, commit: str, name: str = "timeseries") -> None:
    path = root / ".github" / "qvr-ci.toml"
    path.write_text(
        path.read_text()
        + f'\n[bootstrap.{name}]\nrepository = "{url}"\ncommit = "{commit}"\n'
        "workspace = true\n"
    )


def _requirement(
    version: str = "0.2.0", reference: str = f"@{OTHER}/timeseries"
) -> str:
    return (
        f'\n[workspaces]\ntimeseries = {{ version = "{version}", '
        f'workspace = "{reference}" }}\n'
    )


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ('workspace = "yes"\n', "workspace must be true or false"),
        ('workspace = true\npath = "packages/clocks"\n', "remove path"),
        ("workspaces = true\n", "unknown keys: workspaces"),
    ],
)
def test_workspace_pin_configuration(grammars: Path, table: str, message: str) -> None:
    path = grammars / ".github" / "qvr-ci.toml"
    path.write_text(
        path.read_text() + f'\n[bootstrap.timeseries]\nrepository = "{SLUG}"\n'
        f'commit = "{"a" * 40}"\n{table}'
    )
    with pytest.raises(ci.CiError, match=message):
        ci.read_config(grammars)


def test_workspace_pin_links_every_member(grammars: Path, tmp_path: Path) -> None:
    url, commit = _pinned_workspace_repository(tmp_path)
    _root_package(grammars, extra=_requirement())
    workspace = grammars / "qvr-workspace.toml"
    workspace.write_text(
        workspace.read_text() + _requirement("0.2.0", "@timeseries.example/timeseries")
    )
    _pin_workspace(grammars, url, commit)
    config = _config(grammars)
    assert config.bootstrap[0].workspace
    stage = tmp_path / "stage"
    stage.mkdir()
    packages = ci.stage_sources(grammars, config, stage)
    assert {"clocks", "observation", "examples"} <= set(packages)
    for package in ("examples", "grammar", "ccg"):
        staged = (packages[package] / "qvr.toml").read_text()
        assert "[workspaces]" not in staged
        assert "clocks = {git = " in staged and "observation = {git = " in staged
    assert "clocks = {git = " in (packages["observation"] / "qvr.toml").read_text()
    assert "[workspaces]" not in (stage / "source" / "qvr-workspace.toml").read_text()


def test_a_check_finds_the_pinned_members_the_repository_depends_on(
    grammars: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, commit = _pinned_workspace_repository(tmp_path)
    manifest = grammars / "packages" / "grammar" / "qvr.toml"
    clocks = _sibling("clocks", "0.3.0", OTHER, workspace="timeseries")
    manifest.write_text(manifest.read_text() + f"clocks = {clocks}\n")
    _pin_workspace(grammars, url, commit)
    given: list[dict[str, str]] = []

    def record(
        arguments: list[str], cwd: Path, env: Mapping[str, str] | None = None
    ) -> None:
        if ci.PACKAGES_VARIABLE in (env or {}):
            given.append(json.loads((env or {})[ci.PACKAGES_VARIABLE]))
            return
        request = PinRequest.model_validate_json(Path(arguments[3]).read_text())
        assert [pin.name for pin in request.pins] == ["clocks"]
        reads = PinReads(packages=(PinRead(name="clocks", directory="/read/clocks"),))
        Path(arguments[4]).write_text(reads.model_dump_json())

    monkeypatch.setattr(ci, "run_command", record)
    stage = tmp_path / "stage"
    stage.mkdir()
    ci.source(grammars, _config(grammars), "ccg", stage=stage)
    staged = (stage / "source" / "packages").resolve()
    assert given[-1] == {
        "clocks": "/read/clocks",
        **{name: str(staged / name) for name in ("grammar", "categorial", "ccg")},
    }


def test_pinned_members_inherit_their_workspace_requirements(
    grammars: Path, tmp_path: Path
) -> None:
    url, commit = _pinned_workspace_repository(
        tmp_path,
        extra=_requirement("0.1.0", f"@{OTHER}/recordings").replace(
            "timeseries =", "recordings ="
        ),
    )
    _root_package(grammars, extra=_requirement())
    _pin_workspace(grammars, url, commit)
    stage = tmp_path / "stage"
    stage.mkdir()
    with pytest.raises(
        ci.CiError, match=r"(clocks|observation) depends on the workspace .*recordings"
    ):
        ci.stage_sources(grammars, _config(grammars), stage)


@pytest.mark.parametrize(
    ("requirement", "message"),
    [
        (_requirement("0.3.0"), "pinned version 0.2.0 does not satisfy"),
        (_requirement("0.2.0", f"@{DID}/timeseries"), f"released by {OTHER}"),
        (
            _requirement("0.1.0", f"@{OTHER}/recordings").replace(
                "timeseries =", "recordings ="
            ),
            r"no \[bootstrap.recordings\] workspace pin",
        ),
    ],
)
def test_workspace_requirement_rejections(
    grammars: Path, tmp_path: Path, requirement: str, message: str
) -> None:
    url, commit = _pinned_workspace_repository(tmp_path)
    _root_package(grammars, extra=requirement)
    _pin_workspace(grammars, url, commit)
    stage = tmp_path / "stage"
    stage.mkdir()
    with pytest.raises(ci.CiError, match=message):
        ci.stage_sources(grammars, _config(grammars), stage)


@pytest.mark.parametrize(
    ("declaration", "named"),
    [
        ('"0.3.0"', "clocks"),
        (_sibling("clocks", "0.3.0", OTHER, workspace="recordings"), "recordings/"),
    ],
)
def test_a_pin_must_be_the_package_a_dependency_names(
    grammars: Path, tmp_path: Path, declaration: str, named: str
) -> None:
    url, commit = _pinned_workspace_repository(tmp_path)
    manifest = grammars / "packages" / "grammar" / "qvr.toml"
    manifest.write_text(manifest.read_text() + f"clocks = {declaration}\n")
    _pin_workspace(grammars, url, commit)
    stage = tmp_path / "stage"
    stage.mkdir()
    with pytest.raises(
        ci.CiError, match=f"depends on {named}.* staged for it is timeseries/clocks"
    ):
        ci.stage_sources(grammars, _config(grammars), stage)


def test_workspace_pin_rejections(grammars: Path, tmp_path: Path) -> None:
    url, commit = _pinned_workspace_repository(tmp_path)
    _root_package(grammars, extra=_requirement())
    _pin_workspace(grammars, url, commit, name="recordings")
    first = tmp_path / "first"
    first.mkdir()
    with pytest.raises(ci.CiError, match="names another workspace"):
        ci.stage_sources(grammars, _config(grammars), first)
    package_url, package_commit = _pinned_repository(tmp_path)
    _add_pins(grammars, package_url, package_commit, {"logic": "packages/logic"})
    path = grammars / ".github" / "qvr-ci.toml"
    path.write_text(
        path.read_text().replace("[bootstrap.recordings]", "[bootstrap.timeseries]")
    )
    second = tmp_path / "second"
    second.mkdir()
    with pytest.raises(ci.CiError, match="unused bootstrap pins: logic"):
        ci.stage_sources(grammars, _config(grammars), second)
    _add_pins(grammars, url, commit, {"clocks": "packages/clocks"})
    third = tmp_path / "third"
    third.mkdir()
    with pytest.raises(ci.CiError, match="both provide clocks"):
        ci.stage_sources(grammars, _config(grammars), third)


def test_workspace_pin_needs_a_workspace_repository(
    grammars: Path, tmp_path: Path
) -> None:
    url, commit = _pinned_repository(tmp_path)
    _root_package(grammars, extra=_requirement())
    _pin_workspace(grammars, url, commit)
    stage = tmp_path / "stage"
    stage.mkdir()
    with pytest.raises(ci.CiError, match="has no root qvr-workspace.toml"):
        ci.stage_sources(grammars, _config(grammars), stage)


# Plan, publish, verify ---------------------------------------------------------


class MemoryRepository:
    """One account's records in memory, with CIDs that change with content."""

    def __init__(self, did: str) -> None:
        self.did = did
        self.handle = ""
        self.records: dict[tuple[str, str], StoredRecord] = {}

    def list_records(self, collection: str) -> Iterator[StoredRecord]:
        for (kind, _), record in sorted(self.records.items()):
            if kind == collection:
                yield record

    def get_record(self, collection: str, rkey: str) -> StoredRecord | None:
        return self.records.get((collection, rkey))

    def create_record(
        self, collection: str, rkey: str, value: Mapping[str, JsonValue]
    ) -> StoredRecord:
        if (collection, rkey) in self.records:
            raise atindex.PackageIndexError(f"{collection}/{rkey} exists")
        return self.put_record(collection, rkey, value)

    def put_record(
        self,
        collection: str,
        rkey: str,
        value: Mapping[str, JsonValue],
        *,
        swap_record: str | None = None,
    ) -> StoredRecord:
        body = json.loads(json.dumps(dict(value), sort_keys=True))
        cid = (
            "bafy"
            + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:20]
        )
        record = StoredRecord(rkey=rkey, cid=cid, value=body)
        self.records[(collection, rkey)] = record
        return record

    def delete_record(
        self, collection: str, rkey: str, *, swap_record: str | None = None
    ) -> None:
        record = self.records.pop((collection, rkey))
        assert swap_record in (None, record.cid)

    def collections(self) -> tuple[str, ...]:
        return tuple(sorted({collection for collection, _ in self.records}))


def _entry(identity: ci.ReleaseIdentity, member: ci.Member) -> IndexEntry:
    return IndexEntry(
        name=member.name,
        workspace=member.workspace,
        version=Version.parse(member.version),
        url=URL,
        commit=identity.commit,
        subdir=member.subdir(),
        modules=tuple(
            LockedModule(path=path, core="a" * 64, interface="b" * 64)
            for path in member.modules
        ),
        dependencies=tuple(
            IndexRequirement(
                name=dependency.name,
                workspace=dependency.reference()[1].workspace,
                minimum=Version.parse(dependency.version),
                package=package_uri(*dependency.reference()),
            )
            for dependency in member.dependencies
        ),
    )


class Release:
    """A release of the grammars fixture against an in-memory publisher."""

    def __init__(
        self, root: Path, commit: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.root = root
        self.config = _config(root)
        self.repository = MemoryRepository(DID)
        self.environ = {
            **_event(tmp_path, "v0.1.0", commit),
            "QVR_ATPROTO_IDENTIFIER": "grammars.example",
            "QVR_ATPROTO_APP_PASSWORD": "placeholder",
        }
        self.identity = ci.release_identity(root, self.config, self.environ)
        self.members = ci.ordered_members(ci.member_manifests(root, self.config), DID)
        self.actions: list[str] = []
        self.plan_path = tmp_path / "plan.json"
        monkeypatch.setattr(ci.atindex, "connect_repository", self._connect)
        monkeypatch.setattr(ci.atindex, "connect_owned_repository", self._connect)
        monkeypatch.setattr(ci, "publish_record", self._dry_run)
        monkeypatch.setattr(ci, "request_grant", self._grant)
        monkeypatch.setattr(ci, "install_as_consumer", self._install)
        monkeypatch.setattr(ci, "publish_workspace", self._workspace)
        self.index = MemoryRepository(INDEX)

    def _connect(self, url: str | None = None) -> MemoryRepository:
        return self.index if url == f"at://{INDEX}" else self.repository

    def api(self, path: str) -> JsonObject:
        if path == f"repos/{SLUG}":
            return {"private": False}
        if "/runs?" in path:
            return {"workflow_runs": [_run(self.identity.commit)]}
        return {
            "jobs": _jobs(
                self.config,
                ci.source_checks(self.root, self.config),
                self.identity.commit,
            )
        }

    def _dry_run(
        self,
        actor: str,
        url: str,
        commit: str,
        cache: GitCache,
        *,
        repository: MemoryRepository,
        subdir: str,
        dry_run: bool,
    ) -> tuple[IndexEntry, str]:
        assert dry_run and actor == f"at://{DID}" and commit == self.identity.commit
        member = next(item for item in self.members if item.subdir() == subdir)
        for dependency in member.dependencies:
            assert atindex.Publisher(repository).versions(dependency.reference()[1]), (
                f"{member.name} was prepared before its sibling {dependency.name}"
            )
        self.actions.append(f"prepare {member.name}")
        return _entry(self.identity, member), ""

    def _grant(self, index: str, name: str, *, workspace: bool) -> str:
        assert index == f"at://{INDEX}"
        self.actions.append(f"request {'workspace' if workspace else 'package'} {name}")
        return ""

    def _install(
        self,
        identity: ci.ReleaseIdentity,
        members: tuple[ci.Member, ...],
        records: Mapping[str, atindex.PublishedVersion],
        environ: Mapping[str, str],
    ) -> None:
        assert set(records) == {member.name for member in members}
        assert all(
            record.entry.commit == identity.commit for record in records.values()
        )
        self.actions.append("install")

    def _workspace(
        self,
        repository: MemoryRepository,
        version: Version,
        url: str,
        revision: str,
        cache: GitCache,
        *,
        documentation: str,
        display_name: str | None,
        description: str | None,
        dry_run: bool = False,
        check: bool = False,
        exact_members: bool,
    ) -> JsonObject:
        assert (version.render(), revision) == ("0.1.0", self.identity.commit)
        label = "check" if check else "dry-run" if dry_run else "write"
        self.actions.append(f"workspace {label}")
        return {"status": "published", "uri": "at://workspace"}

    def publish(self, entry: IndexEntry) -> None:
        atindex.Publisher(self.repository).publish(entry)


@pytest.fixture
def release(
    released: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Release:
    root, commit = released
    return Release(root, commit, tmp_path, monkeypatch)


def test_plan_publish_and_rerun(release: Release, tmp_path: Path) -> None:
    output = tmp_path / "github-output"
    environ = {**release.environ, "GITHUB_OUTPUT": str(output)}
    planned = ci.plan(
        release.root,
        release.config,
        release.plan_path,
        environ=environ,
        api=release.api,
    )
    assert set(planned.records) == {"grammar"}
    assert release.actions == ["prepare grammar"]
    digest = hashlib.sha256(release.plan_path.read_bytes()).hexdigest()
    assert output.read_text() == f"sha256={digest}\n"
    release.actions.clear()
    environ = {**release.environ, "QVR_PUBLICATION_PLAN_SHA256": digest}
    written = ci.publish(
        release.root,
        release.config,
        release.plan_path,
        environ=environ,
        api=release.api,
    )
    assert written == ("grammars/grammar", "grammars/categorial", "grammars/ccg")
    assert release.actions == [
        "prepare categorial",
        "prepare ccg",
        "install",
        "workspace dry-run",
        "workspace write",
        "request workspace grammars",
    ]
    release.actions.clear()
    assert (
        ci.publish(
            release.root,
            release.config,
            release.plan_path,
            environ=environ,
            api=release.api,
        )
        == ()
    )
    assert release.actions[0] == "install"


def test_release_publishes_members_but_not_the_root_package(
    grammars: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _root_package(grammars)
    commit = commit_all(grammars, "release grammars 0.1.0", tag="v0.1.0")
    git(grammars, "update-ref", "refs/remotes/origin/main", commit)
    rooted = Release(grammars, commit, tmp_path, monkeypatch)
    planned = ci.plan(
        rooted.root,
        rooted.config,
        rooted.plan_path,
        environ=rooted.environ,
        api=rooted.api,
    )
    assert [member.name for member in planned.members] == [
        "grammar",
        "categorial",
        "ccg",
    ]
    digest = hashlib.sha256(rooted.plan_path.read_bytes()).hexdigest()
    environ = {**rooted.environ, "QVR_PUBLICATION_PLAN_SHA256": digest}
    written = ci.publish(
        rooted.root, rooted.config, rooted.plan_path, environ=environ, api=rooted.api
    )
    assert written == ("grammars/grammar", "grammars/categorial", "grammars/ccg")
    ci.verify(rooted.root, rooted.config, environ=rooted.environ)
    assert rooted.actions[-1] == "workspace check"


def test_interrupted_release_resumes(release: Release) -> None:
    planned = ci.plan(
        release.root,
        release.config,
        release.plan_path,
        environ=release.environ,
        api=release.api,
    )
    release.publish(_entry(release.identity, planned.members[0]))
    digest = hashlib.sha256(release.plan_path.read_bytes()).hexdigest()
    environ = {**release.environ, "QVR_PUBLICATION_PLAN_SHA256": digest}
    written = ci.publish(
        release.root,
        release.config,
        release.plan_path,
        environ=environ,
        api=release.api,
    )
    assert written == ("grammars/categorial", "grammars/ccg")


@pytest.mark.parametrize("drift", ["digest", "versions", "credentials"])
def test_publish_refuses_drift(release: Release, drift: str) -> None:
    ci.plan(
        release.root,
        release.config,
        release.plan_path,
        environ=release.environ,
        api=release.api,
    )
    digest = hashlib.sha256(release.plan_path.read_bytes()).hexdigest()
    environ = {**release.environ, "QVR_PUBLICATION_PLAN_SHA256": digest}
    message = {
        "digest": "planning job's digest",
        "versions": "changed since planning",
        "credentials": "credentials",
    }[drift]
    if drift == "digest":
        environ["QVR_PUBLICATION_PLAN_SHA256"] = "0" * 64
    elif drift == "versions":
        member = release.members[0]
        release.publish(
            _entry(release.identity, member).with_(version=Version.parse("0.0.9"))
        )
    else:
        del environ["QVR_ATPROTO_APP_PASSWORD"]
    with pytest.raises(ci.CiError, match=message):
        ci.publish(
            release.root,
            release.config,
            release.plan_path,
            environ=environ,
            api=release.api,
        )
    assert not any(action.startswith("workspace") for action in release.actions)


def test_existing_records_must_match_the_source(release: Release) -> None:
    member = release.members[0]
    publisher = atindex.Publisher(release.repository)
    entry = _entry(release.identity, member)
    release.publish(entry.with_(subdir="packages/other"))
    with pytest.raises(ci.CiError, match="differs from packages/grammar") as raised:
        ci.check_existing(release.root, release.identity, member, publisher)
    assert "module grammar: core" in str(raised.value)


def test_a_content_equal_record_from_another_repository_is_reused(
    release: Release, tmp_path: Path
) -> None:
    member = release.members[0]
    publisher = atindex.Publisher(release.repository)
    built = content_entry(
        str(release.root),
        release.identity.commit,
        member.subdir(),
        GitCache(tmp_path / "cache"),
        pin=record_pin,
    )
    elsewhere = built.with_(
        name=member.name,
        version=Version.parse(member.version),
        url="https://github.com/someone/grammar.git",
        commit="f" * 40,
        subdir="",
    )
    release.publish(elsewhere)
    found = ci.check_existing(release.root, release.identity, member, publisher)
    assert found is not None and found.entry.url == elsewhere.url
    exact = release.identity.with_(
        settings=release.identity.settings.with_(exact_members=True)
    )
    with pytest.raises(ci.CiError, match="must be at the release commit"):
        ci.check_existing(release.root, exact, member, publisher)


def test_reuse_needs_an_equal_member_tree(release: Release) -> None:
    member = release.members[0]
    first = release.identity.commit
    (release.root / "README.md").write_text("workspace only\n")
    second = commit_all(release.root, "touch the root only")
    (release.root / "packages" / "grammar" / "CHANGELOG.md").write_text("edited\n")
    third = commit_all(release.root, "edit grammar")
    release.publish(_entry(release.identity, member))
    publisher = atindex.Publisher(release.repository)
    assert first != second
    later = release.identity.with_(commit=second)
    assert ci.check_existing(release.root, later, member, publisher) is not None
    exact = later.with_(settings=later.settings.with_(exact_members=True))
    with pytest.raises(ci.CiError, match="must be at the release commit"):
        ci.check_existing(release.root, exact, member, publisher)
    with pytest.raises(ci.CiError, match="differs from packages/grammar"):
        ci.check_existing(release.root, later.with_(commit=third), member, publisher)


def test_verify_requires_every_member(release: Release) -> None:
    with pytest.raises(ci.CiError, match="grammar 0.1.0 is not published"):
        ci.verify(release.root, release.config, environ=release.environ)
    for member in release.members:
        release.publish(_entry(release.identity, member))
    ci.verify(release.root, release.config, environ=release.environ)
    assert release.actions == ["install", "workspace check"]


def test_plan_records_the_package_record_shape(release: Release) -> None:
    planned = ci.plan(
        release.root,
        release.config,
        release.plan_path,
        environ=release.environ,
        api=release.api,
    )
    record = json.loads(planned.records["grammar"])
    assert record["package"]["uri"] == package_uri(DID, GRAMMAR)
    assert record["name"] == "grammar" and record["version"] == "0.1.0"
    assert release.repository.get_record(PACKAGE_COLLECTION, GRAMMAR.key()) is None


def test_the_workspace_requests_its_own_name(release: Release) -> None:
    """One request names the workspace; a grant to it ends the requests."""
    assert ci.request_release_grant(release.config, release.members) == "grammars"
    assert release.actions == ["request workspace grammars"]
    release.actions.clear()
    key = WORKSPACE_ENTRY_COLLECTION, "grammars"
    grant = atindex.Grant(name="grammars", subject=workspace_uri(DID, "grammars"))
    release.index.put_record(*key, atindex.grant_record(grant))
    assert ci.request_release_grant(release.config, release.members) == ""
    release.index.put_record(
        *key,
        atindex.grant_record(grant.with_(subject=workspace_uri(OTHER, "grammars"))),
    )
    with pytest.raises(ci.CiError, match=f"already grants grammars to at://{OTHER}"):
        ci.request_release_grant(release.config, release.members)
    assert release.actions == []


def test_no_name_is_requested_without_an_index(release: Release) -> None:
    for index in ("", DID):
        config = release.config.with_(release=release.config.release.with_(index=index))
        assert ci.request_release_grant(config, release.members) == ""
    assert release.actions == []


def test_a_single_package_requests_its_own_name(release: Release) -> None:
    config = release.config.with_(workspace="")
    member = release.members[0].with_(workspace="")
    assert ci.request_release_grant(config, [member]) == "grammar"
    assert release.actions == ["request package grammar"]


def test_publishing_withdraws_the_requests_the_index_granted(release: Release) -> None:
    subject = workspace_uri(DID, "grammars")
    release.index.put_record(
        WORKSPACE_ENTRY_COLLECTION,
        "grammars",
        atindex.grant_record(atindex.Grant(name="grammars", subject=subject)),
    )
    stored = release.repository.put_record(
        WORKSPACE_COLLECTION, "grammars", workspace_value("grammars", URL)
    )
    release.repository.put_record(
        WORKSPACE_REQUEST_COLLECTION,
        request_key(INDEX, subject),
        {
            "$type": WORKSPACE_REQUEST_COLLECTION,
            "index": INDEX,
            "name": "grammars",
            "workspace": {"uri": subject, "cid": stored.cid},
            "createdAt": CREATED,
        },
    )
    assert len(ci.withdraw_requests(release.config)) == 1
    assert ci.withdraw_requests(release.config) == ()
    assert not list(release.repository.list_records(WORKSPACE_REQUEST_COLLECTION))
