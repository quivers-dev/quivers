"""Worked example: gathering five packages into one workspace.

One publisher releases ``grammar``, ``categorial``, ``ccg``, ``mg``, and
``tlg`` from five repositories, each granted by the index; ``ccg`` and
``tlg`` depend on ``categorial`` and ``grammar``. The packages then move into
one repository that holds the workspace ``grammars``, and are named
``grammars/<name>`` from there on. The steps, in order:

1. the consolidated repository holds the five members and a
   ``qvr-workspace.toml``, with member tags ``<name>/v<version>``;
2. a lockfile written against the five packages keeps building;
3. each member is published at 0.3.0 with the content its package had, and a
   succession says the package moved into the workspace, established without an
   endorsement since one account publishes both;
4. the workspace release 0.1.0 pins the members, and the index grants the
   workspace its name;
5. a ``gathered`` workspace claim relates the five packages' 0.3.0 releases to
   it, each continued by its succession;
6. ``grammars/grammar`` 0.4.0 is checked against 0.3.0, and the workspace's
   next release states that member change;
7. a dependent of the workspace selects the members, and one that still names a
   package by the name the index granted it reaches the same member.

Each step asserts what its mutation would break.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

from quivers.packages._workspace_release import publish_workspace  # noqa: E402
from quivers.packages.atindex import Publisher, record_key  # noqa: E402
from quivers.packages.atlineage import ProvenanceView, claim_succession  # noqa: E402
from quivers.packages.atnames import COLLECTION, PackageName, package_uri  # noqa: E402
from quivers.packages.atprovenance import (  # noqa: E402
    publish_workspace_derivation,
    workspace_establishment,
)
from quivers.packages.atrepo import JsonObject  # noqa: E402
from quivers.packages.bump import BumpError  # noqa: E402
from quivers.packages.lineage import StrongRef  # noqa: E402
from quivers.packages.release import grant, publish_record  # noqa: E402
from quivers.packages.versions import Version  # noqa: E402
from quivers.packages.workspace import Workspace  # noqa: E402

from tests.packages._network import (  # noqa: E402
    ALICE,
    INDEX,
    INDEX_DID,
    FakeNetwork,
    fake_network,
)
from tests.packages._support import (  # noqa: E402
    bare_clone,
    cache_at,
    commit_all,
    git,
    package_manifest,
    push,
    write_package,
)

PUBLISHER = "alice.test"
NAMES = ("grammar", "categorial", "ccg", "mg", "tlg")
RELEASE_COLLECTION = "dev.quivers.workspace.release"
INDEXES = f'default = "{INDEX}"\n'
NEEDED = ("categorial", "grammar")

SOURCES = {
    "grammar": """export define unit() : Real !{} =
    return 1.0

export define spare() : Real !{} =
    return 2.0
""",
    "categorial": """export define slash() : Real !{} =
    return 0.5
""",
    "ccg": """import categorial.lib as C
import grammar.lib as G

export define combine() : Real !{} =
    let s <- C.slash()
    let u <- G.unit()
    return s
""",
    "mg": """export define merge() : Real !{} =
    return 0.25
""",
    "tlg": """import categorial.lib as C
import grammar.lib as G

export define derive() : Real !{} =
    let s <- C.slash()
    let u <- G.unit()
    return u
""",
}

# grammar 0.4.0 drops ``spare``, which no member uses: a breaking change.
GRAMMAR_NEXT = """export define unit() : Real !{} =
    return 1.0
"""

USES_ALL = """import grammar.lib as G
import categorial.lib as C
import ccg.lib as CC
import mg.lib as M
import tlg.lib as T

export define main() : Real !{} =
    let a <- CC.combine()
    let b <- T.derive()
    let c <- M.merge()
    return a
"""


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


def _manifest(name: str, version: str = "0.3.0", *, member: bool = False) -> str:
    """A package's manifest, alone or as a member of the workspace."""
    declared = (
        '{{ version = "0.3.0", package = "@alice.test/grammars/{}" }}'
        if member
        else '"0.3.0"'
    )
    dependencies = "".join(
        f"{needed} = {declared.format(needed)}\n"
        for needed in (NEEDED if name in ("ccg", "tlg") else ())
    )
    return package_manifest(name, version, dependencies, INDEXES)


class Repositories:
    """The five original repositories and the consolidated one."""

    def __init__(self, network: FakeNetwork, tmp_path: Path) -> None:
        self.network = network
        self.tmp_path = tmp_path
        self.cache = cache_at(tmp_path, "publisher")
        self.urls: dict[str, str] = {}
        self.root = tmp_path / "grammars-src"
        self.bare = tmp_path / "grammars.git"
        self.url = ""

    def publish_original(self, name: str, version: str) -> None:
        """Publish one version of a package from its own repository."""
        root = self.tmp_path / f"{name}-src"
        write_package(root, _manifest(name, version), {f"{name}.lib": SOURCES[name]})
        tag = f"v{version}"
        commit_all(root, tag, tag=tag)
        bare = self.tmp_path / f"{name}.git"
        if bare.exists():
            push(root, bare)
        else:
            self.urls[name] = bare_clone(root, bare)
        publish_record(
            f"at://{ALICE}",
            self.urls[name],
            tag,
            self.cache,
            repository=self.network.repository(ALICE),
        )

    def consolidate(self) -> None:
        """Write the five members and the workspace manifest, and tag them."""
        for name in NAMES:
            write_package(
                self.root / "packages" / name,
                _manifest(name, member=True),
                {f"{name}.lib": SOURCES[name]},
            )
        listed = ", ".join(f'"packages/{name}"' for name in NAMES)
        (self.root / "qvr-workspace.toml").write_text(
            f'[workspace]\nname = "grammars"\nmembers = [{listed}]\n', encoding="utf-8"
        )
        commit_all(self.root, "consolidate the grammar packages", tag="v0.1.0")
        for name in NAMES:
            git(self.root, "tag", f"{name}/v0.3.0")
        self.url = bare_clone(self.root, self.bare)
        git(self.root, "push", "--tags", str(self.bare))

    def publish_member(self, name: str, version: str, source: str) -> None:
        """Tag and publish a changed member version."""
        write_package(
            self.root / "packages" / name,
            _manifest(name, version, member=True),
            {f"{name}.lib": source},
        )
        tag = f"{name}/v{version}"
        commit_all(self.root, tag, tag=tag)
        push(self.root, self.bare)
        git(self.root, "push", "--tags", str(self.bare))
        self.publish_tagged(name, version)

    def publish_tagged(self, name: str, version: str) -> None:
        """Publish a member version at its tag in the consolidated repository."""
        publish_record(
            f"at://{ALICE}",
            self.url,
            f"{name}/v{version}",
            self.cache,
            repository=self.network.repository(ALICE),
            subdir=f"packages/{name}",
        )

    def release_workspace(self, version: str, tag: str) -> JsonObject:
        """Publish a release of the ``grammars`` workspace."""
        return publish_workspace(
            self.network.repository(ALICE),
            Version.parse(version),
            self.url,
            tag,
            self.cache,
        )


def _starting_point(network: FakeNetwork, tmp_path: Path) -> Repositories:
    """Five repositories, each at 0.3.0, each granted (grammar also at 0.2.0)."""
    repositories = Repositories(network, tmp_path)
    repositories.publish_original("grammar", "0.2.0")
    for name in NAMES:
        repositories.publish_original(name, "0.3.0")
        grant(INDEX, f"@{PUBLISHER}/{name}", repository=network.repository(INDEX_DID))
    return repositories


def _dependent(
    tmp_path: Path, directory: str, dependencies: str, extra: str = ""
) -> Path:
    return write_package(
        tmp_path / directory,
        package_manifest(
            directory,
            "0.1.0",
            dependencies,
            INDEXES,
            modules=(f"{directory}.run",),
            extra=extra,
        ),
        {f"{directory}.run": USES_ALL},
    )


def _record(
    network: FakeNetwork, name: str, version: str, workspace: str = ""
) -> StrongRef:
    key = record_key(
        PackageName(member=name, workspace=workspace), Version.parse(version)
    )
    return StrongRef(
        uri=f"at://{ALICE}/{COLLECTION}/{key}", cid=network.cid(ALICE, COLLECTION, key)
    )


def test_consolidating_the_grammar_packages(
    network: FakeNetwork, tmp_path: Path
) -> None:
    repositories = _starting_point(network, tmp_path)
    individually = "".join(f'{name} = "0.3.0"\n' for name in NAMES)
    before = Workspace(_dependent(tmp_path, "proofs", individually))
    locked = before.lock()
    pinned = {package.name: package.record for package in locked.packages}
    assert {name: pinned[name] for name in NAMES} == {
        name: _record(network, name, "0.3.0").cid for name in NAMES
    }

    # 1. The consolidated repository, with member tags for the old versions.
    repositories.consolidate()
    tags = git(repositories.root, "tag", "--list").split()
    assert {"v0.1.0", *(f"{name}/v0.3.0" for name in NAMES)} <= set(tags)

    # 2. Nothing that names the five packages changes.
    rebuilt, _modules = before.build()
    assert rebuilt == locked

    # 3. Each package moves into the workspace, its 0.3.0 content unchanged.
    repository = network.repository(ALICE)
    for name in NAMES:
        repositories.publish_tagged(name, "0.3.0")
        old = _record(network, name, "0.3.0")
        claim_succession(
            repository,
            ProvenanceView(),
            package_uri(ALICE, PackageName(member=name)),
            package_uri(ALICE, PackageName(member=name, workspace="grammars")),
            republished={old.uri: _record(network, name, "0.3.0", "grammars")},
        )
    records = set(network.keys(ALICE, COLLECTION))

    # 4. The workspace pins those records, and no other version is published.
    result = repositories.release_workspace("0.1.0", "v0.1.0")
    assert set(network.keys(ALICE, COLLECTION)) == records
    members = result["members"]
    assert isinstance(members, list)
    released: dict[str, str] = {}
    for member in members:
        assert isinstance(member, dict)
        release = member["release"]
        assert isinstance(release, dict)
        uri, cid = release["uri"], release["cid"]
        assert isinstance(uri, str) and isinstance(cid, str)
        released[uri] = cid
    pinned_members = [_record(network, name, "0.3.0", "grammars") for name in NAMES]
    assert released == {record.uri: record.cid for record in pinned_members}
    grant(
        INDEX,
        f"@{PUBLISHER}/grammars",
        workspace=True,
        repository=network.repository(INDEX_DID),
    )

    # 5. A gathered claim: one account, so no endorsement is missing.
    view = ProvenanceView()
    workspace_release = StrongRef(
        uri=f"at://{ALICE}/{RELEASE_COLLECTION}/grammars:0.1.0",
        cid=network.cid(ALICE, RELEASE_COLLECTION, "grammars:0.1.0"),
    )
    claim = publish_workspace_derivation(
        repository,
        view,
        "gathered",
        [_record(network, name, "0.3.0") for name in NAMES],
        workspace_release,
        trust=(INDEX_DID,),
    )
    assert {edge.via for edge in claim.members or ()} == {"lineage"}
    established = workspace_establishment(view, claim.claim.uri, (INDEX_DID,))
    assert established.state == "established"
    assert established.missing == ()

    # 6. Dropping ``spare`` from grammars/grammar is breaking, so 0.3.1 is refused.
    with pytest.raises(BumpError):
        repositories.publish_member("grammar", "0.3.1", GRAMMAR_NEXT)
    assert "grammars.grammar:0.3.1" not in network.keys(ALICE, COLLECTION)
    repositories.publish_member("grammar", "0.4.0", GRAMMAR_NEXT)
    entry = Publisher.open(ALICE).entry(
        PackageName(member="grammar", workspace="grammars"), Version.parse("0.4.0")
    )
    assert (entry.url, entry.subdir) == (repositories.url, "packages/grammar")
    # The workspace's next release states the member change: grammar left
    # its compatibility line, so the workspace leaves its line too.
    commit_all(repositories.root, "grammars 0.2.0", tag="v0.2.0")
    push(repositories.root, repositories.bare)
    git(repositories.root, "push", "--tags", str(repositories.bare))
    with pytest.raises(BumpError, match="grammar moved from 0.3.0 to 0.4.0"):
        repositories.release_workspace("0.1.1", "v0.2.0")
    changed = repositories.release_workspace("0.2.0", "v0.2.0")
    assert changed["change"] == "major"

    # 7. Depending on the workspace, or on the packages by their granted names,
    # selects the five members the 0.1.0 release pins.
    workspaces = (
        '[workspaces]\ngrammars = { version = "0.1.0", workspace = '
        f'"@{PUBLISHER}/grammars" }}\n'
    )
    after = Workspace(_dependent(tmp_path, "gathered", "", workspaces)).lock()
    (selected,) = after.workspaces
    assert selected.version == Version.parse("0.1.0")
    renamed = Workspace(_dependent(tmp_path, "renamed", individually)).lock()
    for lock in (after, renamed):
        assert {
            package.name: package.record
            for package in lock.packages
            if package.name in NAMES
        } == {
            name: record.cid for name, record in zip(NAMES, pinned_members, strict=True)
        }
