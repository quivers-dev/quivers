"""Worked example: consolidating five packages into one workspace repository.

One publisher releases ``grammar``, ``categorial``, ``ccg``, ``mg``, and
``tlg`` from five repositories, each granted by the index; ``ccg`` and
``tlg`` depend on ``categorial`` and ``grammar`` by index name. The
packages then move into one repository that also holds a workspace. No
identity changes: the publisher, the names, and every version record stay,
so the move needs no succession and no derivation. The steps, in order:

1. the consolidated repository holds the five members and a
   ``qvr-workspace.toml``, with member tags ``<name>/v<version>``;
2. a lockfile written against the old repositories keeps building;
3. each package's metadata names the consolidated repository as its source;
4. the workspace release ``grammars`` 0.1.0 pins the existing 0.3.0 records,
   accepted because each member directory builds to the same content;
5. a ``gathered`` workspace claim relates the five 0.3.0 releases to it,
   established with no endorsement since one account wrote everything;
6. ``grammar`` 0.4.0 is published from the consolidated repository and
   checked against 0.3.0 from the old one, and the workspace's next release
   states that member change;
7. a dependent may replace its five dependencies with one ``[workspaces]``
   entry and selects the same releases.

Each step asserts what its mutation would break.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

from quivers.packages._workspace_release import publish_workspace  # noqa: E402
from quivers.packages.atindex import Publisher  # noqa: E402
from quivers.packages.atlineage import ProvenanceView  # noqa: E402
from quivers.packages.atnames import COLLECTION, METADATA_COLLECTION  # noqa: E402
from quivers.packages.atprovenance import (  # noqa: E402
    publish_workspace_derivation,
    workspace_establishment,
)
from quivers.packages.atrepo import JsonObject  # noqa: E402
from quivers.packages.bump import BumpError  # noqa: E402
from quivers.packages.lineage import StrongRef  # noqa: E402
from quivers.packages.metadata import write_package_metadata  # noqa: E402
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
DEVELOPED_IN = "https://github.com/quivers-dev/grammars"
NAMES = ("grammar", "categorial", "ccg", "mg", "tlg")
RELEASE_COLLECTION = "dev.quivers.workspace.release"
INDEXES = f'default = "{INDEX}"\n'
ON_INDEX = 'categorial = "0.3.0"\ngrammar = "0.3.0"\n'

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


def _dependencies(name: str) -> str:
    return ON_INDEX if name in ("ccg", "tlg") else ""


def _manifest(name: str, version: str = "0.3.0") -> str:
    return package_manifest(name, version, _dependencies(name), INDEXES)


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
                _manifest(name),
                {f"{name}.lib": SOURCES[name]},
            )
        listed = ", ".join(f'"packages/{name}"' for name in NAMES)
        (self.root / "qvr-workspace.toml").write_text(
            f"[workspace]\nmembers = [{listed}]\n", encoding="utf-8"
        )
        commit_all(self.root, "consolidate the grammar packages", tag="v0.1.0")
        for name in NAMES:
            git(self.root, "tag", f"{name}/v0.3.0")
        self.url = bare_clone(self.root, self.bare)
        git(self.root, "push", "--tags", str(self.bare))

    def publish_member(self, name: str, version: str, source: str) -> None:
        """Publish a member version from the consolidated repository."""
        write_package(
            self.root / "packages" / name,
            _manifest(name, version),
            {f"{name}.lib": source},
        )
        tag = f"{name}/v{version}"
        commit_all(self.root, tag, tag=tag)
        push(self.root, self.bare)
        git(self.root, "push", "--tags", str(self.bare))
        publish_record(
            f"at://{ALICE}",
            self.url,
            tag,
            self.cache,
            repository=self.network.repository(ALICE),
            subdir=f"packages/{name}",
        )

    def release_workspace(self, version: str, tag: str) -> JsonObject:
        """Publish a release of the ``grammars`` workspace."""
        return publish_workspace(
            self.network.repository(ALICE),
            "grammars",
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


def _record(network: FakeNetwork, name: str, version: str) -> StrongRef:
    key = f"{name}:{version}"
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
    records = set(network.keys(ALICE, COLLECTION))

    # 1. The consolidated repository, with member tags for the old versions.
    repositories.consolidate()
    tags = git(repositories.root, "tag", "--list").split()
    assert {"v0.1.0", *(f"{name}/v0.3.0" for name in NAMES)} <= set(tags)

    # 2. No identity change: every record stays and the old lock still builds.
    assert set(network.keys(ALICE, COLLECTION)) == records
    rebuilt, _modules = before.build()
    assert rebuilt == locked

    # 3. Each package names the repository new versions come from.
    for name in NAMES:
        write_package_metadata(
            network.repository(ALICE),
            name,
            description=None,
            tags=None,
            cache=cache_at(tmp_path, "metadata"),
            source=DEVELOPED_IN,
        )
        assert network.value(ALICE, METADATA_COLLECTION, name)["source"] == DEVELOPED_IN

    # 4. The workspace pins the existing 0.3.0 records: each member directory
    # builds to their content, so no package version is published.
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
    assert released == {
        _record(network, name, "0.3.0").uri: _record(network, name, "0.3.0").cid
        for name in NAMES
    }

    # 5. A gathered claim: one account, so no witness and no endorsement.
    view = ProvenanceView()
    workspace_release = StrongRef(
        uri=f"at://{ALICE}/{RELEASE_COLLECTION}/grammars:0.1.0",
        cid=network.cid(ALICE, RELEASE_COLLECTION, "grammars:0.1.0"),
    )
    claim = publish_workspace_derivation(
        network.repository(ALICE),
        view,
        "gathered",
        [_record(network, name, "0.3.0") for name in NAMES],
        workspace_release,
        trust=(INDEX_DID,),
    )
    established = workspace_establishment(view, claim.claim.uri, (INDEX_DID,))
    assert established.state == "established"
    assert established.missing == ()

    # 6. grammar 0.4.0 from the consolidated repository is compared with 0.3.0
    # from the old one: dropping ``spare`` is breaking, so 0.3.1 is refused.
    with pytest.raises(BumpError):
        repositories.publish_member("grammar", "0.3.1", GRAMMAR_NEXT)
    assert "grammar:0.3.1" not in network.keys(ALICE, COLLECTION)
    repositories.publish_member("grammar", "0.4.0", GRAMMAR_NEXT)
    entry = Publisher.open(ALICE).entry("grammar", Version.parse("0.4.0"))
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

    # 7. A dependent may depend on the workspace instead; with the 0.1.0
    # release it selects the same five records the individual lock pinned.
    workspaces = (
        '[workspaces]\ngrammars = { version = "0.1.0", workspace = '
        f'"@{PUBLISHER}/grammars" }}\n'
    )
    after = Workspace(_dependent(tmp_path, "gathered", "", workspaces)).lock()
    assert {
        package.name: package.record
        for package in after.packages
        if package.name in NAMES
    } == {name: _record(network, name, "0.3.0").cid for name in NAMES}
    (selected,) = after.workspaces
    assert selected.version == Version.parse("0.1.0")
