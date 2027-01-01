"""Resolution across lineages: successions join publications into one package.

A package that moved from alice to bob is one lineage once alice endorses
bob's succession claim. Requirements through either publication select one
version, the lockfile records the succession, and a strict replay reads it
from the lockfile alone. Each test names the mutation it must reject.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

from quivers.cli import main  # noqa: E402
from quivers.packages.atlineage import (  # noqa: E402
    ProvenanceView,
    claim_succession,
    endorse,
    revoke,
    succession_record,
    CarriedRelease,
)
from quivers.packages.atindex import Publisher, PublishedVersion
from quivers.packages.atnames import (  # noqa: E402
    COLLECTION,
    SUCCESSION_COLLECTION,
    PackageName,
)
from quivers.packages.lineage import StrongRef  # noqa: E402
from quivers.packages.lockfile import (  # noqa: E402
    LockedEvidence,
    LockedSuccession,
    parse_lockfile,
    read_lockfile,
    render_lockfile,
)
from quivers.packages.bump import BumpError  # noqa: E402
from quivers.packages.release import ReleaseError, grant, publish_record  # noqa: E402
from quivers.packages.resolve import Origin, ResolutionError  # noqa: E402
from quivers.packages.versions import Version  # noqa: E402
from quivers.packages.workspace import Workspace  # noqa: E402

from tests.packages._network import (  # noqa: E402
    ALICE,
    BOB,
    CAROL,
    INDEX,
    INDEX_DID,
    FakeNetwork,
    fake_network,
)
from tests.packages._support import (  # noqa: E402
    bare_clone,
    cache_at,
    commit_all,
    package_manifest,
    push,
    write_package,
)

PACKAGE = "dev.quivers.package.package"
ALICE_TC = f"at://{ALICE}/{PACKAGE}/timecourse"
BOB_TC = f"at://{BOB}/{PACKAGE}/timecourse"

CLOCK = """export define clock() : Real !{} =
    return 0.25
"""

CLOCK_WIDER = """export define clock() : Real !{} =
    return 0.25

export define tick() : Real !{} =
    return 0.5
"""

CLOCK_NARROWER = """export define tick() : Real !{} =
    return 0.5
"""

USES_CLOCK = """import timecourse.lib as T

export define main() : Real !{} =
    let c <- T.clock()
    return c
"""


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


class Source:
    """One account's repository of a package, published as it is tagged."""

    def __init__(
        self, network: FakeNetwork, tmp_path: Path, did: str, name: str
    ) -> None:
        self.network = network
        self.did = did
        self.name = name
        label = f"{name}-{did.rsplit(':', 1)[-1]}"
        self.root = tmp_path / f"{label}-src"
        self.bare = tmp_path / f"{label}.git"
        self.cache = cache_at(tmp_path, f"{label}-publisher")
        self.url = ""
        self.attempts = 0

    def publish(
        self,
        version: str,
        source: str,
        dependencies: str = "",
        module: str = "lib",
        republish: PublishedVersion | None = None,
    ) -> None:
        write_package(
            self.root,
            package_manifest(
                self.name, version, dependencies, modules=(f"{self.name}.{module}",)
            ),
            {f"{self.name}.{module}": source},
        )
        self.attempts += 1
        tag = f"v{version}-{self.attempts}"
        commit_all(self.root, tag, tag=tag)
        if self.bare.exists():
            push(self.root, self.bare)
        else:
            self.url = bare_clone(self.root, self.bare)
        publish_record(
            f"at://{self.did}",
            self.url,
            tag,
            self.cache,
            repository=self.network.repository(self.did),
            republish=republish,
        )


def _version_ref(network: FakeNetwork, did: str, name: str, version: str) -> StrongRef:
    key = f"{name}:{version}"
    return StrongRef(
        uri=f"at://{did}/{COLLECTION}/{key}", cid=network.cid(did, COLLECTION, key)
    )


def _move(
    network: FakeNetwork,
    tmp_path: Path,
    *,
    endorsed: bool = True,
    models: bool = False,
) -> str:
    """alice publishes timecourse 0.1.0; bob republishes it and claims the move.

    With ``models``, carol publishes models, depending on alice's
    timecourse, before the move.
    """
    Source(network, tmp_path, ALICE, "timecourse").publish("0.1.0", CLOCK)
    if models:
        _models(network, tmp_path)
    Source(network, tmp_path, BOB, "timecourse").publish("0.1.0", CLOCK)
    view = ProvenanceView()
    claim = claim_succession(
        network.repository(BOB),
        view,
        ALICE_TC,
        BOB_TC,
        republished={
            _version_ref(network, ALICE, "timecourse", "0.1.0").uri: _version_ref(
                network, BOB, "timecourse", "0.1.0"
            )
        },
    )
    if endorsed:
        endorse(network.repository(ALICE), view, claim.claim.uri)
    return claim.claim.uri


def _models(network: FakeNetwork, tmp_path: Path) -> None:
    """carol's models 0.1.0 depends on the predecessor's URI."""
    Source(network, tmp_path, CAROL, "models").publish(
        "0.1.0",
        USES_CLOCK,
        'timecourse = { version = "0.1.0", package = "@alice.test/timecourse" }\n',
    )


USES_MODELS = """import models.lib as M

export define main() : Real !{} =
    let c <- M.main()
    return c
"""


def _app(
    tmp_path: Path, dependencies: str, name: str = "app", run: str = USES_CLOCK
) -> Path:
    return write_package(
        tmp_path / name,
        package_manifest(name, "0.1.0", dependencies, modules=(f"{name}.run",)),
        {f"{name}.run": run},
    )


BOTH = (
    'timecourse = { version = "0.1.0", package = "@bob.test/timecourse" }\n'
    'models = { version = "0.1.0", package = "@carol.test/models" }\n'
)


def test_build_reaching_both_publications_resolves_once(
    network: FakeNetwork, tmp_path: Path
) -> None:
    claim = _move(network, tmp_path, models=True)
    workspace = Workspace(_app(tmp_path, BOTH))
    lock = workspace.lock()
    timecourse = lock.package("timecourse")
    assert timecourse is not None
    # One timecourse: the successor's release of the paired version.
    assert (timecourse.location, timecourse.version) == (BOB_TC, Version.parse("0.1.0"))
    assert timecourse.record == network.cid(BOB, COLLECTION, "timecourse:0.1.0")
    (succession,) = lock.successions
    assert (succession.claim, succession.predecessor, succession.successor) == (
        claim,
        ALICE_TC,
        BOB_TC,
    )
    (evidence,) = succession.evidence
    assert evidence.kind == "endorsement" and evidence.uri.startswith(f"at://{ALICE}/")
    text = (workspace.root / "qvr.lock").read_text()
    assert "lock-version = 6" in text and "[[succession.evidence]]" in text
    # A strict replay reads the lineage from the lockfile and the release
    # cache alone.
    workspace.fetch()
    network.records.clear()
    replayed, _modules = workspace.build(offline=True)
    assert replayed == lock


def test_unendorsed_succession_does_not_join(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _move(network, tmp_path, endorsed=False, models=True)
    with pytest.raises(ResolutionError) as raised:
        Workspace(_app(tmp_path, BOTH)).lock()
    message = str(raised.value)
    assert "timecourse resolves to two packages" in message
    assert "no established succession joins them" in message


def test_paired_version_keeps_a_locked_predecessor_release(
    network: FakeNetwork, tmp_path: Path
) -> None:
    Source(network, tmp_path, ALICE, "timecourse").publish("0.1.0", CLOCK)
    _models(network, tmp_path)
    app = _app(
        tmp_path,
        'models = { version = "0.1.0", package = "@carol.test/models" }\n',
        run=USES_MODELS,
    )
    workspace = Workspace(app)
    before = workspace.lock()
    pinned = before.package("timecourse")
    assert pinned is not None and pinned.location == ALICE_TC
    assert "[[succession]]" not in (app / "qvr.lock").read_text()
    Source(network, tmp_path, BOB, "timecourse").publish("0.1.0", CLOCK)
    view = ProvenanceView()
    claim = claim_succession(
        network.repository(BOB),
        view,
        ALICE_TC,
        BOB_TC,
        republished={
            _version_ref(network, ALICE, "timecourse", "0.1.0").uri: _version_ref(
                network, BOB, "timecourse", "0.1.0"
            )
        },
    )
    endorse(network.repository(ALICE), view, claim.claim.uri)
    # The pre-move lockfile still builds, and relocking keeps its pin.
    workspace.build()
    after = workspace.lock()
    kept = after.package("timecourse")
    assert kept is not None
    assert (kept.location, kept.record) == (pinned.location, pinned.record)
    assert after.successions == ()
    # A new lock without the pin takes the successor's release and records
    # the succession it crosses.
    (app / "qvr.lock").unlink()
    fresh = workspace.lock()
    moved = fresh.package("timecourse")
    assert moved is not None and moved.location == BOB_TC
    assert [item.claim for item in fresh.successions] == [claim.claim.uri]


def test_orphan_release_is_not_a_version(network: FakeNetwork, tmp_path: Path) -> None:
    _move(network, tmp_path)
    alice = Source(network, tmp_path, ALICE, "timecourse")
    alice.root = tmp_path / "timecourse-alice-src"
    alice.bare = tmp_path / "timecourse-alice.git"
    alice.url = alice.bare.resolve().as_uri()
    alice.publish("0.2.0", CLOCK_WIDER)
    app = _app(
        tmp_path,
        'timecourse = { version = "0.2.0", package = "@alice.test/timecourse" }\n',
    )
    with pytest.raises(ResolutionError) as raised:
        Workspace(app).lock()
    assert (
        f"timecourse 0.2.0 was published by {ALICE_TC} after it endorsed the "
        f"succession to {BOB_TC}; it is not a version of the package"
    ) in str(raised.value)


def test_version_collision_without_pair(network: FakeNetwork, tmp_path: Path) -> None:
    Source(network, tmp_path, ALICE, "timecourse").publish("0.1.0", CLOCK)
    Source(network, tmp_path, BOB, "timecourse").publish("0.1.0", CLOCK)
    view = ProvenanceView()
    # bob carries alice's 0.1.0 without pairing his own 0.1.0 with it.
    claim = claim_succession(network.repository(BOB), view, ALICE_TC, BOB_TC)
    endorse(network.repository(ALICE), view, claim.claim.uri)
    app = _app(
        tmp_path,
        'timecourse = { version = "0.1.0", package = "@bob.test/timecourse" }\n',
    )
    with pytest.raises(ResolutionError, match="package-succession-collision") as raised:
        Workspace(app).lock()
    message = str(raised.value)
    assert f"at://{ALICE}/{COLLECTION}/timecourse:0.1.0" in message
    assert f"at://{BOB}/{COLLECTION}/timecourse:0.1.0" in message


def test_a_successor_requirement_reaches_carried_versions(
    network: FakeNetwork, tmp_path: Path
) -> None:
    # bob carries alice's 0.1.0 and publishes only 0.2.0 himself.
    Source(network, tmp_path, ALICE, "timecourse").publish("0.1.0", CLOCK)
    Source(network, tmp_path, BOB, "timecourse").publish("0.2.0", CLOCK_WIDER)
    view = ProvenanceView()
    claim = claim_succession(network.repository(BOB), view, ALICE_TC, BOB_TC)
    endorse(network.repository(ALICE), view, claim.claim.uri)
    app = _app(
        tmp_path,
        'timecourse = { version = "0.1.0", package = "@bob.test/timecourse" }\n',
    )
    lock = Workspace(app).lock()
    pinned = lock.package("timecourse")
    assert pinned is not None
    assert (pinned.location, pinned.version.render()) == (ALICE_TC, "0.1.0")
    # The requirement names bob, the release is alice's: the build relies on
    # the succession.
    assert [item.claim for item in lock.successions] == [claim.claim.uri]


def test_strict_replay_refuses_a_rewritten_claim(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _move(network, tmp_path, models=True)
    workspace = Workspace(_app(tmp_path, BOTH))
    lock = workspace.lock()
    (succession,) = lock.successions
    changed = lock.with_(successions=(succession.with_(record="bafyanotherclaim"),))
    workspace.write_lock(changed)
    with pytest.raises(ResolutionError, match="disagrees with its CID"):
        workspace.fetch()


def test_lock_prints_the_succession_it_crosses(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _move(network, tmp_path, models=True)
    app = _app(tmp_path, BOTH)
    monkeypatch.chdir(app)
    monkeypatch.setattr(sys, "argv", ["qvr", "lock"])
    assert main() == 0
    out = capsys.readouterr().out
    assert f"  succeeds {ALICE_TC} (endorsed by {ALICE})" in out
    lock = read_lockfile(app)
    assert lock is not None and len(lock.successions) == 1


def test_succession_lock_entries_round_trip() -> None:
    entry = LockedSuccession(
        claim=f"at://{BOB}/{SUCCESSION_COLLECTION}/3mbx",
        record="bafyclaim",
        predecessor=ALICE_TC,
        successor=BOB_TC,
        evidence=(
            LockedEvidence(
                kind="endorsement",
                uri=f"at://{ALICE}/dev.quivers.provenance.endorsement/3mby",
                record="bafyendorse",
            ),
        ),
    )
    base = parse_lockfile('lock-version = 6\nroot = "app"\ndependencies = []\n')
    text = render_lockfile(base.with_(successions=(entry,)))
    assert "lock-version = 6" in text
    assert render_lockfile(parse_lockfile(text)) == text
    assert parse_lockfile(text).successions == (entry,)
    with pytest.raises(Exception, match="lock-version is 4"):
        parse_lockfile(text.replace("lock-version = 6", "lock-version = 4"))


def test_a_raw_claim_without_endorsement_never_joins(
    network: FakeNetwork, tmp_path: Path
) -> None:
    Source(network, tmp_path, ALICE, "timecourse").publish("0.1.0", CLOCK)
    Source(network, tmp_path, BOB, "timecourse").publish("0.2.0", CLOCK_WIDER)
    # A claim record bob writes alone carries alice's release.
    network.repository(BOB).create_record(
        SUCCESSION_COLLECTION,
        "3mbxraw",
        succession_record(
            StrongRef(uri=ALICE_TC, cid=network.cid(ALICE, PACKAGE, "timecourse")),
            StrongRef(uri=BOB_TC, cid=network.cid(BOB, PACKAGE, "timecourse")),
            [
                CarriedRelease(
                    release=_version_ref(network, ALICE, "timecourse", "0.1.0")
                )
            ],
        ),
    )
    app = _app(
        tmp_path,
        'timecourse = { version = "0.1.0", package = "@bob.test/timecourse" }\n',
    )
    with pytest.raises(ResolutionError, match="has no version 0.1.0"):
        Workspace(app).lock()


def test_a_version_published_after_the_move_records_the_head(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _move(network, tmp_path)
    # carol names alice's publication; the build crosses to bob's release.
    _models(network, tmp_path)
    dependencies = network.value(CAROL, COLLECTION, "models:0.1.0")["dependencies"]
    assert isinstance(dependencies, list) and len(dependencies) == 1
    (dependency,) = dependencies
    assert isinstance(dependency, dict) and dependency["package"] == BOB_TC


def test_publish_compares_across_the_lineage(
    network: FakeNetwork, tmp_path: Path
) -> None:
    Source(network, tmp_path, ALICE, "timecourse").publish("0.1.0", CLOCK_WIDER)
    bob = Source(network, tmp_path, BOB, "timecourse")
    bob.publish("0.1.0", CLOCK_WIDER)
    view = ProvenanceView()
    claim = claim_succession(
        network.repository(BOB),
        view,
        ALICE_TC,
        BOB_TC,
        republished={
            _version_ref(network, ALICE, "timecourse", "0.1.0").uri: _version_ref(
                network, BOB, "timecourse", "0.1.0"
            )
        },
    )
    endorse(network.repository(ALICE), view, claim.claim.uri)
    # bob's next version drops an export of the lineage's 0.1.0.
    with pytest.raises(BumpError):
        bob.publish("0.1.1", CLOCK_NARROWER)
    assert (BOB, COLLECTION, "timecourse:0.1.1") not in network.records
    bob.publish("0.2.0", CLOCK_NARROWER)


def test_publish_refuses_a_lineage_version_unless_republished(
    network: FakeNetwork, tmp_path: Path
) -> None:
    Source(network, tmp_path, ALICE, "timecourse").publish("0.1.0", CLOCK)
    bob = Source(network, tmp_path, BOB, "timecourse")
    bob.publish("0.2.0", CLOCK_WIDER)
    view = ProvenanceView()
    claim = claim_succession(network.repository(BOB), view, ALICE_TC, BOB_TC)
    endorse(network.repository(ALICE), view, claim.claim.uri)
    with pytest.raises(
        ReleaseError, match="already a version of the package"
    ) as raised:
        bob.publish("0.1.0", CLOCK)
    assert "--republish @did:plc:alice/timecourse@0.1.0" in str(raised.value)
    carried = Publisher(network.repository(ALICE)).version(
        PackageName(member="timecourse"), Version.parse("0.1.0")
    )
    with pytest.raises(ReleaseError, match="is not the content of") as raised:
        bob.publish("0.1.0", CLOCK_NARROWER, republish=carried)
    assert "module timecourse.lib" in str(raised.value)
    assert (BOB, COLLECTION, "timecourse:0.1.0") not in network.records
    bob.publish("0.1.0", CLOCK, republish=carried)
    assert (BOB, COLLECTION, "timecourse:0.1.0") in network.records


def test_info_reports_the_lineage(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _move(network, tmp_path)
    app = write_package(
        tmp_path / "viewer",
        package_manifest("viewer", "0.1.0", indexes='main = "at://index.test"\n'),
        {"viewer.lib": CLOCK},
    )
    monkeypatch.chdir(app)
    monkeypatch.setattr(sys, "argv", ["qvr", "info", "@alice.test/timecourse"])
    assert main() == 0
    out = capsys.readouterr().out
    assert f"lineage    {BOB_TC}" in out
    assert f"moved to   {BOB_TC} (endorsement by {ALICE})" in out
    monkeypatch.setattr(sys, "argv", ["qvr", "info", "@bob.test/timecourse"])
    assert main() == 0
    out = capsys.readouterr().out
    assert f"moved from {ALICE_TC} (endorsement by {ALICE})" in out


def test_revoked_endorsement(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    Source(network, tmp_path, ALICE, "timecourse").publish("0.1.0", CLOCK)
    app = _app(
        tmp_path,
        'timecourse = { version = "0.1.0", package = "@alice.test/timecourse" }\n',
    )
    workspace = Workspace(app)
    workspace.lock()
    Source(network, tmp_path, BOB, "timecourse").publish("0.1.0", CLOCK)
    view = ProvenanceView()
    claim = claim_succession(
        network.repository(BOB),
        view,
        ALICE_TC,
        BOB_TC,
        republished={
            _version_ref(network, ALICE, "timecourse", "0.1.0").uri: _version_ref(
                network, BOB, "timecourse", "0.1.0"
            )
        },
    )
    endorsement = endorse(network.repository(ALICE), view, claim.claim.uri)
    # The requirement moves to bob; the lock keeps alice's paired release, so
    # it crosses the succession.
    (app / "qvr.toml").write_text(
        package_manifest(
            "app",
            "0.1.0",
            'timecourse = { version = "0.1.0", package = "@bob.test/timecourse" }\n',
            modules=("app.run",),
        ),
        encoding="utf-8",
    )
    crossed = workspace.lock()
    pinned = crossed.package("timecourse")
    assert pinned is not None and pinned.location == ALICE_TC
    assert [item.claim for item in crossed.successions] == [claim.claim.uri]
    workspace.fetch()
    revoke(network.repository(ALICE), view, endorsement.ref.uri, "withdrawn")
    # A strict replay reads the succession from the lockfile, not the network.
    replayed, _modules = workspace.build(offline=True)
    assert replayed == crossed
    # Relocking no longer crosses it, and --check says why.
    monkeypatch.chdir(app)
    monkeypatch.setattr(sys, "argv", ["qvr", "lock", "--check"])
    assert main() == 0
    err = capsys.readouterr().err
    assert (
        f"warning[succession-revoked-since-lock]: qvr.lock records the succession {claim.claim.uri}"
        in err
    )
    relocked = read_lockfile(app)
    assert relocked is not None and relocked.successions == ()
    moved = relocked.package("timecourse")
    assert moved is not None and moved.location == BOB_TC


def test_origin_keeps_the_named_publication_and_its_lineage() -> None:
    through_alice = Origin(kind="atproto", location=ALICE_TC, lineage=BOB_TC)
    through_bob = Origin(kind="atproto", location=BOB_TC, lineage=BOB_TC)
    elsewhere = Origin(kind="atproto", location=ALICE_TC, lineage=ALICE_TC)
    assert through_alice.reaches(through_bob)
    assert not through_alice.reaches(elsewhere)
    # Only an atproto origin is keyed by its lineage.
    assert not Origin(kind="index", location="a", lineage="x").reaches(
        Origin(kind="index", location="b", lineage="x")
    )


def test_a_requirement_through_a_moved_publication_names_it(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _move(network, tmp_path, models=True)
    # carol also publishes a timecourse that no succession joins to bob's.
    Source(network, tmp_path, CAROL, "timecourse").publish("0.1.0", CLOCK)
    app = _app(
        tmp_path,
        'timecourse = { version = "0.1.0", package = "@carol.test/timecourse" }\n'
        'models = { version = "0.1.0", package = "@carol.test/models" }\n',
    )
    with pytest.raises(ResolutionError) as raised:
        Workspace(app).lock()
    message = str(raised.value)
    # models names alice's publication: its origin keeps that location, while
    # its lineage (bob's head) is what decides that the two are different.
    carol_tc = f"at://{CAROL}/{PACKAGE}/timecourse"
    named = {f"timecourse ({carol_tc})", f"timecourse ({ALICE_TC})"}
    assert all(item in message for item in named)
    assert BOB_TC not in message.split("resolves to two packages", 1)[1].split(";")[0]


def test_update_prints_the_succession_it_crosses(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    Source(network, tmp_path, ALICE, "timecourse").publish("0.1.0", CLOCK)
    app = _app(
        tmp_path,
        'timecourse = { version = "0.1.0", package = "@alice.test/timecourse" }\n',
    )
    Workspace(app).lock()
    Source(network, tmp_path, BOB, "timecourse").publish("0.1.1", CLOCK_WIDER)
    view = ProvenanceView()
    claim = claim_succession(network.repository(BOB), view, ALICE_TC, BOB_TC)
    endorse(network.repository(ALICE), view, claim.claim.uri)
    monkeypatch.chdir(app)
    monkeypatch.setattr(sys, "argv", ["qvr", "update", "timecourse", "--dry-run"])
    assert main() == 0
    out = capsys.readouterr().out
    assert "update timecourse 0.1.0 -> 0.1.1" in out
    assert f"  succeeds {ALICE_TC} (endorsed by {ALICE})" in out
    monkeypatch.setattr(sys, "argv", ["qvr", "update", "timecourse"])
    assert main() == 0
    out = capsys.readouterr().out
    assert "locked timecourse 0.1.1" in out
    assert f"  succeeds {ALICE_TC} (endorsed by {ALICE})" in out
    # A second update crosses nothing new and prints no succession.
    monkeypatch.setattr(sys, "argv", ["qvr", "update", "timecourse"])
    assert main() == 0
    assert "succeeds" not in capsys.readouterr().out


def _grant_in_index(network: FakeNetwork, reference: str) -> None:
    grant(INDEX, reference, repository=network.repository(INDEX_DID))


def _search(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    directory: Path,
    query: str,
) -> list[str]:
    monkeypatch.chdir(directory)
    monkeypatch.setattr(sys, "argv", ["qvr", "search", query, "--index", INDEX])
    assert main() == 0
    return capsys.readouterr().out.splitlines()


def test_search_lists_one_row_per_lineage(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    Source(network, tmp_path, ALICE, "timecourse").publish("0.1.0", CLOCK)
    _grant_in_index(network, "@alice.test/timecourse")
    bob = Source(network, tmp_path, BOB, "timecourse")
    bob.publish("0.1.1", CLOCK_WIDER)
    # carol publishes timecourse too, outside any succession.
    Source(network, tmp_path, CAROL, "timecourse").publish("0.9.0", CLOCK)
    view = ProvenanceView()
    claim = claim_succession(network.repository(BOB), view, ALICE_TC, BOB_TC)
    # Claimed but not endorsed: the grant's row is alice's publication alone.
    (row,) = _search(monkeypatch, capsys, tmp_path, "time")
    assert row == f"timecourse 0.1.0  @{ALICE}/timecourse (active)"
    endorse(network.repository(ALICE), view, claim.claim.uri)
    (row,) = _search(monkeypatch, capsys, tmp_path, "time")
    # One row: the lineage's head and newest version, and where it moved
    # from; carol's release joins no lineage and is not counted.
    assert row == (
        f"timecourse 0.1.1  @{BOB}/timecourse (active), moved from @{ALICE}/timecourse"
    )
    assert CAROL not in row
    # A grant to the head itself lists the same row once.
    _grant_in_index(network, "@bob.test/timecourse")
    (row,) = _search(monkeypatch, capsys, tmp_path, "time")
    assert row.startswith(f"timecourse 0.1.1  @{BOB}/timecourse (active)")
