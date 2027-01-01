"""The ``qvr provenance`` command line against a fake atproto network.

Record-level commands (move, endorse, revoke, attest, verify, show, and
workspace claims) run on version records published directly; ``derive``,
``publish``, and ``verify --source`` build real packages in temporary git
repositories. Every refusal code and every exit status is exercised.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

from quivers.cli import main  # noqa: E402
from quivers.packages import atindex  # noqa: E402
from quivers.packages.atindex import Publisher, PublishedVersion  # noqa: E402
from quivers.packages.atlineage import ProvenanceView, endorse  # noqa: E402
from quivers.packages.atnames import (  # noqa: E402
    ATTESTATION_COLLECTION,
    DERIVATION_COLLECTION,
    ENDORSEMENT_COLLECTION,
    PACKAGE_COLLECTION,
    SUCCESSION_COLLECTION,
    WORKSPACE_COLLECTION,
    WORKSPACE_DERIVATION_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    PackageName,
    package_uri,
)
from quivers.packages.atprovenance import publish_derivation  # noqa: E402
from quivers.packages.atrepo import JsonObject, RecordRepository, actor_of  # noqa: E402
from quivers.packages.index import IndexEntry, LockedModule  # noqa: E402
from quivers.packages.interface import InterfaceSymbol  # noqa: E402
from quivers.packages.lineage import StrongRef, rkey_of  # noqa: E402
from quivers.packages.provenance import (  # noqa: E402
    ClaimRelease,
    Export,
    change_level,
    export_digest,
    infer_pairs,
    module_of,
)
from quivers.packages.release import (  # noqa: E402
    package_version_interface,
    publish_record,
)
from quivers.packages.versions import Version  # noqa: E402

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
    git,
    package_manifest,
    write_package,
)

TRUST = ("--trust", INDEX)
TID = re.compile(r"/([a-z2-7]{13})\b")


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


class Session:
    """The account ``connect_owned_repository`` signs in as."""

    def __init__(self, network: FakeNetwork, monkeypatch: pytest.MonkeyPatch) -> None:
        self.did = ALICE
        self.network = network
        monkeypatch.setattr(atindex, "connect_owned_repository", self.connect)

    def connect(self, url: str | None = None) -> RecordRepository:
        return self.network.repository(actor_of(url) if url else self.did)


@pytest.fixture
def session(network: FakeNetwork, monkeypatch: pytest.MonkeyPatch) -> Session:
    return Session(network, monkeypatch)


def qvr(capsys: pytest.CaptureFixture[str], *arguments: str) -> tuple[int, str, str]:
    status = main(["provenance", *arguments])
    out, err = capsys.readouterr()
    return status, out, err


def _entry(
    name: str,
    version: str = "0.1.0",
    *,
    core: str = "c0",
    url: str = "",
    commit: str = "a" * 40,
    workspace: str = "",
) -> IndexEntry:
    return IndexEntry(
        name=name,
        workspace=workspace,
        version=Version.parse(version),
        url=url or f"https://example.org/{name}.git",
        commit=commit,
        modules=(LockedModule(path=f"{name}.core", core=core, interface="1f"),),
    )


def _publish(network: FakeNetwork, did: str, entry: IndexEntry) -> PublishedVersion:
    return Publisher(network.repository(did)).publish(entry)


def _only(network: FakeNetwork, did: str, collection: str) -> str:
    (rkey,) = network.keys(did, collection)
    return f"at://{did}/{collection}/{rkey}"


def _normalized(text: str) -> str:
    return TID.sub("/TID", text)


# -- moves -------------------------------------------------------------------------


@pytest.fixture
def moved(network: FakeNetwork) -> tuple[PublishedVersion, PublishedVersion]:
    """Bob's timecourse 0.1.0, republished unchanged by Alice."""
    old = _publish(network, BOB, _entry("timecourse"))
    new = _publish(network, ALICE, _entry("timecourse"))
    return old, new


def test_move_transcript(
    session: Session,
    network: FakeNetwork,
    moved: tuple[PublishedVersion, PublishedVersion],
    capsys: pytest.CaptureFixture[str],
) -> None:
    status, out, _ = qvr(
        capsys,
        "move",
        "timecourse",
        "--from",
        "@bob.test",
        "--republish",
        "0.1.0",
        *TRUST,
    )
    assert status == 0
    claim = _only(network, ALICE, SUCCESSION_COLLECTION)
    assert out == (
        "checked timecourse 0.1.0: 1 module pins, 0 data pins, dependencies, "
        "Quivers (any) equal\n"
        f"claimed {claim}\n"
        "  carried: timecourse 0.1.0 (republished by alice.test)\n"
        "the predecessor endorses it with:\n"
        f"  qvr provenance endorse {claim}\n"
    )


def test_move_dry_run_writes_nothing(
    session: Session,
    network: FakeNetwork,
    moved: tuple[PublishedVersion, PublishedVersion],
    capsys: pytest.CaptureFixture[str],
) -> None:
    status, out, _ = qvr(
        capsys,
        "move",
        "timecourse",
        "--from",
        "@bob.test",
        "--republish",
        "0.1.0",
        "--dry-run",
        "--json",
        *TRUST,
    )
    assert status == 0
    payload = json.loads(out)
    assert payload["dry_run"] is True
    assert payload["claim"]["predecessor"]["uri"] == package_uri(
        BOB, PackageName(member="timecourse")
    )
    assert network.keys(ALICE, SUCCESSION_COLLECTION) == ()


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        (("--from", "@bob.test/other"), "succession-name-mismatch"),
        (("--from", "@alice.test"), "succession-same-publication"),
        (("--from", "@bob.test"), "succession-collision"),
        (("--from", "@nobody.test", "--republish", "0.1.0"), "provenance-reference"),
    ],
)
def test_move_refusals(
    session: Session,
    network: FakeNetwork,
    moved: tuple[PublishedVersion, PublishedVersion],
    capsys: pytest.CaptureFixture[str],
    arguments: tuple[str, ...],
    code: str,
) -> None:
    status, _, err = qvr(capsys, "move", "timecourse", *arguments, *TRUST)
    assert status == 1
    assert err.startswith(f"qvr provenance: {code}: ")
    assert network.keys(ALICE, SUCCESSION_COLLECTION) == ()


def test_move_refuses_a_changed_republication(
    session: Session, network: FakeNetwork, capsys: pytest.CaptureFixture[str]
) -> None:
    _publish(network, BOB, _entry("timecourse"))
    _publish(network, ALICE, _entry("timecourse", core="c1"))
    status, out, _ = qvr(
        capsys,
        "move",
        "timecourse",
        "--from",
        "@bob.test",
        "--republish",
        "0.1.0",
        "--json",
        *TRUST,
    )
    assert status == 1
    error = json.loads(out)["error"]
    assert error["code"] == "succession-not-identical"
    assert "module timecourse.core: core c0 / c1" in error["message"]


def test_move_refuses_a_second_established_succession(
    session: Session,
    network: FakeNetwork,
    moved: tuple[PublishedVersion, PublishedVersion],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        qvr(
            capsys,
            "move",
            "timecourse",
            "--from",
            "@bob.test",
            "--republish",
            "0.1.0",
            *TRUST,
        )[0]
        == 0
    )
    claim = _only(network, ALICE, SUCCESSION_COLLECTION)
    endorse(network.repository(BOB), ProvenanceView(), claim)
    _publish(network, CAROL, _entry("timecourse", "0.2.0"))
    session.did = CAROL
    status, _, err = qvr(capsys, "move", "timecourse", "--from", "@bob.test", *TRUST)
    assert status == 1
    assert f"succession-exists: the established succession {claim}" in err


# -- endorse, revoke, attest, verify, show ---------------------------------------------


@pytest.fixture
def claimed(
    session: Session,
    network: FakeNetwork,
    moved: tuple[PublishedVersion, PublishedVersion],
    capsys: pytest.CaptureFixture[str],
) -> str:
    assert (
        qvr(
            capsys,
            "move",
            "timecourse",
            "--from",
            "@bob.test",
            "--republish",
            "0.1.0",
            *TRUST,
        )[0]
        == 0
    )
    return _only(network, ALICE, SUCCESSION_COLLECTION)


def test_verify_exit_statuses(
    session: Session,
    network: FakeNetwork,
    claimed: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    status, out, _ = qvr(capsys, "verify", claimed, *TRUST)
    assert (status, out) == (3, f"{claimed}: claimed\n  awaiting: bob.test\n")
    session.did = BOB
    status, out, _ = qvr(capsys, "endorse", claimed, "--note", "moved", *TRUST)
    assert status == 0
    endorsement = _only(network, BOB, ENDORSEMENT_COLLECTION)
    assert out.endswith(f"endorsed it with {endorsement}\n")
    status, out, _ = qvr(capsys, "verify", claimed, *TRUST)
    assert (status, out) == (
        0,
        f"{claimed}: established\n  endorsed by bob.test: {endorsement}\n",
    )
    assert qvr(capsys, "verify", "@alice.test/timecourse@0.1.0", *TRUST)[0] == 0
    rkey = rkey_of(package_uri(ALICE, PackageName(member="timecourse")))
    network.put(
        ALICE,
        PACKAGE_COLLECTION,
        rkey,
        {**network.value(ALICE, PACKAGE_COLLECTION, rkey), "source": "edited"},
    )
    status, out, _ = qvr(capsys, "verify", claimed, "--json", *TRUST)
    assert status == 1
    (verdict,) = json.loads(out)["claims"]
    assert verdict["establishment"]["state"] == "inconsistent"
    assert verdict["establishment"]["problems"][0]["code"] == "succession-stale-ref"


def test_verify_a_release_with_no_claims(
    session: Session, network: FakeNetwork, capsys: pytest.CaptureFixture[str]
) -> None:
    _publish(network, CAROL, _entry("alone"))
    assert qvr(capsys, "verify", "@carol.test/alone@0.1.0", *TRUST) == (
        0,
        "no claim names @carol.test/alone@0.1.0\n",
        "",
    )


def test_endorse_refusals(
    session: Session,
    network: FakeNetwork,
    claimed: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session.did = CAROL
    status, _, err = qvr(capsys, "endorse", claimed, *TRUST)
    assert status == 1
    assert err.startswith("qvr provenance: provenance-not-a-party: carol.test is not")
    rkey = rkey_of(package_uri(BOB, PackageName(member="timecourse")))
    network.put(
        BOB,
        PACKAGE_COLLECTION,
        rkey,
        {**network.value(BOB, PACKAGE_COLLECTION, rkey), "source": "edited"},
    )
    session.did = BOB
    status, _, err = qvr(capsys, "endorse", claimed, *TRUST)
    assert status == 1
    assert "provenance-endorse-inconsistent" in err
    assert "  succession-stale-ref: " in err
    assert network.keys(BOB, ENDORSEMENT_COLLECTION) == ()


def test_endorse_dry_run(
    session: Session,
    network: FakeNetwork,
    claimed: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session.did = BOB
    status, out, _ = qvr(capsys, "endorse", claimed, "--dry-run", *TRUST)
    assert (status, out.splitlines()[-1]) == (0, "would endorse it")
    assert network.keys(BOB, ENDORSEMENT_COLLECTION) == ()


def test_revoke(
    session: Session,
    network: FakeNetwork,
    claimed: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session.did = BOB
    status, _, err = qvr(capsys, "revoke", claimed, "--reason", "not mine")
    assert status == 1
    assert err.startswith("qvr provenance: provenance-not-author: ")
    session.did = ALICE
    assert qvr(capsys, "revoke", claimed, "--reason", "wrong", "--dry-run")[0] == 0
    assert qvr(capsys, "verify", claimed, *TRUST)[1].startswith(f"{claimed}: claimed")
    status, out, _ = qvr(capsys, "revoke", claimed, "--reason", "wrong")
    assert status == 0 and out.startswith(f"revoked {claimed} with at://{ALICE}/")
    status, out, _ = qvr(capsys, "verify", claimed, *TRUST)
    assert status == 3
    assert out.startswith(f"{claimed}: revoked\n  revoked: at://{ALICE}/")


def test_attest_and_dispute(
    session: Session,
    network: FakeNetwork,
    claimed: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    status, out, _ = qvr(
        capsys,
        "attest",
        claimed,
        "--verdict",
        "attests",
        "--for",
        "bob.test",
        "--reason",
        "account-lost",
        "--index",
        INDEX,
        *TRUST,
    )
    assert status == 0
    attestation = out.splitlines()[-1].removeprefix("recorded attests with ")
    status, out, _ = qvr(capsys, "verify", claimed, *TRUST)
    assert (status, out) == (
        0,
        f"{claimed}: established\n  attested by index.test for bob.test: "
        f"{attestation}\n",
    )
    assert qvr(capsys, "verify", claimed)[0] == 1  # the default index is unreachable
    status, _, err = qvr(
        capsys,
        "attest",
        claimed,
        "--verdict",
        "disputes",
        "--for",
        "bob.test",
        "--index",
        INDEX,
        *TRUST,
    )
    assert status == 1 and "a dispute stands for no party" in err
    assert (
        qvr(
            capsys, "attest", claimed, "--verdict", "disputes", "--index", INDEX, *TRUST
        )[0]
        == 0
    )
    status, out, _ = qvr(capsys, "verify", claimed, *TRUST)
    assert status == 3 and out.startswith(f"{claimed}: disputed\n")


def test_show_transcript(
    session: Session,
    network: FakeNetwork,
    claimed: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    endorse(network.repository(BOB), ProvenanceView(), claimed)
    status, out, _ = qvr(capsys, "show", "@alice.test/timecourse", *TRUST)
    assert status == 0
    assert out == (
        "timecourse (lineage of 2 publications)\n"
        f"  {package_uri(BOB, PackageName(member='timecourse'))}\n"
        "    0.1.0  carried, republished by alice.test\n"
        f"  {package_uri(ALICE, PackageName(member='timecourse'))}  (head)\n"
        "    0.1.0  same content as the predecessor's 0.1.0\n"
        f"  succession established: claim {rkey_of(claimed)}, endorsed by bob.test\n"
        "derived into: (none)\n"
        "derived from: (none)\n"
    )
    status, out, _ = qvr(
        capsys, "show", "@bob.test/timecourse@0.1.0", "--format", "prov-json", *TRUST
    )
    assert status == 0
    document = json.loads(out)
    assert "specializationOf" in document and "alternateOf" in document
    status, out, _ = qvr(capsys, "show", "@alice.test/timecourse", "--json", *TRUST)
    payload = json.loads(out)
    assert [item["version"] for item in payload["lineage"]["versions"]] == [
        {"major": 0, "minor": 1, "patch": 0}
    ]


def test_show_and_verify_refuse_malformed_references(
    session: Session, network: FakeNetwork, capsys: pytest.CaptureFixture[str]
) -> None:
    assert qvr(capsys, "show", "timecourse", *TRUST)[2].startswith(
        "qvr provenance: provenance-reference: "
    )
    assert qvr(capsys, "verify", "@bob.test/timecourse@0.1.0", *TRUST)[0] == 1
    status, _, err = qvr(
        capsys, "verify", f"at://{BOB}/{PACKAGE_COLLECTION}/timecourse", *TRUST
    )
    assert status == 1 and "is not a claim" in err


# -- workspace claims ------------------------------------------------------------------


def _symbol(path: str, kind: str, identity: str) -> InterfaceSymbol:
    return InterfaceSymbol(
        path=path,
        kind=kind,
        module=module_of(path, kind),
        identity=identity,
        body=identity,
        type="t",
    )


SOURCE = (
    _symbol("models.likelihood.reading", "computation", "R"),
    _symbol("models.likelihood.noise", "computation", "N"),
)
READING = (_symbol("reading.models.read", "computation", "R"),)
NOISE = (_symbol("noise.models.noise", "computation", "N"),)


def _claimed_release(
    release: PublishedVersion, symbols: tuple[InterfaceSymbol, ...]
) -> ClaimRelease:
    return ClaimRelease(
        ref=StrongRef(uri=release.uri, cid=release.cid),
        name=release.entry.name,
        version=release.entry.version.render(),
        exports=export_digest(Export.of(symbol) for symbol in symbols),
    )


def _workspace(
    network: FakeNetwork,
    did: str,
    members: list[PublishedVersion],
    name: str = "linking",
) -> str:
    network.put(
        did,
        WORKSPACE_COLLECTION,
        name,
        {
            "$type": WORKSPACE_COLLECTION,
            "name": name,
            "source": f"https://example.org/{name}.git",
            "registry": "",
            "createdAt": "2026-12-15T00:00:00Z",
        },
    )
    release: JsonObject = {
        "$type": WORKSPACE_RELEASE_COLLECTION,
        "workspace": {
            "uri": f"at://{did}/{WORKSPACE_COLLECTION}/{name}",
            "cid": network.cid(did, WORKSPACE_COLLECTION, name),
        },
        "name": name,
        "version": "0.1.0",
        "git": f"https://example.org/{name}.git",
        "commit": "b" * 40,
        "members": [
            {
                "package": {
                    "uri": package_uri(
                        member.uri.split("/")[2], member.entry.identity()
                    ),
                    "cid": network.cid(
                        member.uri.split("/")[2],
                        PACKAGE_COLLECTION,
                        member.entry.identity().key(),
                    ),
                },
                "release": {"uri": member.uri, "cid": member.cid},
                "path": member.entry.name,
            }
            for member in members
        ],
        "createdAt": "2026-12-15T00:00:00Z",
    }
    network.put(did, WORKSPACE_RELEASE_COLLECTION, f"{name}:0.1.0", release)
    return f"@{did}/{name}@0.1.0"


class Factoring:
    """Bob's linking workspace (models, ccg) factored into Alice's.

    Alice splits Bob's ``models`` into ``reading`` and ``noise`` (an
    established derivation) and takes over ``ccg`` (an established
    succession).
    """

    def __init__(self, network: FakeNetwork) -> None:
        self.network = network
        self.models = _publish(network, BOB, _entry("models", workspace="linking"))
        self.reading = _publish(network, ALICE, _entry("reading", workspace="linking"))
        self.noise = _publish(network, ALICE, _entry("noise", workspace="linking"))
        self.old_ccg = _publish(network, BOB, _entry("ccg", workspace="linking"))
        self.new_ccg = _publish(
            network, ALICE, _entry("ccg", "0.2.0", workspace="linking")
        )
        claim = publish_derivation(
            network.repository(ALICE),
            ProvenanceView(),
            sources=(_claimed_release(self.models, SOURCE),),
            targets=(
                _claimed_release(self.reading, READING),
                _claimed_release(self.noise, NOISE),
            ),
            pairs=infer_pairs((SOURCE,), (READING, NOISE)),
            complete=(0,),
            interfaces={
                self.models.uri: SOURCE,
                self.reading.uri: READING,
                self.noise.uri: NOISE,
            },
        )
        self.derivation = claim.claim.uri
        endorse(network.repository(BOB), ProvenanceView(), self.derivation)
        succession = ProvenanceView()
        from_bob = package_uri(BOB, PackageName(member="ccg", workspace="linking"))
        assert succession.record(from_bob) is not None
        self.old = _workspace(network, BOB, [self.models, self.old_ccg])
        self.new = _workspace(network, ALICE, [self.reading, self.noise, self.new_ccg])

    def move_ccg(self, capsys: pytest.CaptureFixture[str], session: Session) -> str:
        session.did = ALICE
        assert qvr(capsys, "move", "linking/ccg", "--from", "@bob.test", *TRUST)[0] == 0
        claim = _only(self.network, ALICE, SUCCESSION_COLLECTION)
        endorse(self.network.repository(BOB), ProvenanceView(), claim)
        return claim


@pytest.fixture
def factoring(session: Session, network: FakeNetwork) -> Factoring:
    return Factoring(network)


def test_recorded_member_map(
    session: Session,
    network: FakeNetwork,
    factoring: Factoring,
    capsys: pytest.CaptureFixture[str],
) -> None:
    factoring.move_ccg(capsys, session)
    arguments = (
        "workspace",
        "--kind",
        "factored",
        "--from",
        factoring.old,
        "--to",
        factoring.new,
        "--witness",
        factoring.derivation,
        *TRUST,
    )
    status, out, _ = qvr(capsys, *arguments, "--dry-run")
    assert status == 0 and out.startswith("would claim (factored)\n")
    assert network.keys(ALICE, WORKSPACE_DERIVATION_COLLECTION) == ()
    status, out, _ = qvr(capsys, *arguments)
    assert status == 0
    claim = _only(network, ALICE, WORKSPACE_DERIVATION_COLLECTION)
    assert out == (
        f"claimed {claim} (factored)\n"
        f"  {factoring.old_ccg.uri} -> {factoring.new_ccg.uri} (lineage)\n"
        f"  {factoring.models.uri} -> {factoring.noise.uri} (derivation)\n"
        f"  {factoring.models.uri} -> {factoring.reading.uri} (derivation)\n"
        "bob.test endorses it with:\n"
        f"  qvr provenance endorse {claim}\n"
    )
    assert qvr(capsys, "verify", claim, *TRUST)[0] == 3
    session.did = BOB
    assert qvr(capsys, "endorse", claim, *TRUST)[0] == 0
    assert qvr(capsys, "verify", claim, *TRUST)[0] == 0
    rkey = rkey_of(claim)
    value = network.value(ALICE, WORKSPACE_DERIVATION_COLLECTION, rkey)
    members = value["members"]
    assert isinstance(members, list)
    network.put(
        ALICE,
        WORKSPACE_DERIVATION_COLLECTION,
        rkey,
        {**value, "members": members[:-1]},
    )
    status, out, _ = qvr(capsys, "verify", claim, *TRUST)
    assert status == 1
    assert "  workspace-members-mismatch: computed edge " in out


def test_factored_needs_a_derivation_edge(
    session: Session,
    network: FakeNetwork,
    factoring: Factoring,
    capsys: pytest.CaptureFixture[str],
) -> None:
    succession = factoring.move_ccg(capsys, session)
    status, _, err = qvr(
        capsys,
        "workspace",
        "--kind",
        "factored",
        "--from",
        factoring.old,
        "--to",
        factoring.new,
        "--witness",
        succession,
        "--new",
        "@alice.test/linking/reading@0.1.0",
        "--new",
        "@alice.test/linking/noise@0.1.0",
        *TRUST,
    )
    assert status == 1
    assert "workspace-kind: a factored workspace needs a derived member" in err
    assert network.keys(ALICE, WORKSPACE_DERIVATION_COLLECTION) == ()


def test_witness_relevance(
    session: Session,
    network: FakeNetwork,
    factoring: Factoring,
    capsys: pytest.CaptureFixture[str],
) -> None:
    factoring.move_ccg(capsys, session)
    elsewhere = _publish(network, CAROL, _entry("tables"))
    copy = _publish(network, CAROL, _entry("charts"))
    symbols = (_symbol("tables.core.t", "computation", "T"),)
    copied = (_symbol("charts.core.t", "computation", "T"),)
    unrelated = publish_derivation(
        network.repository(CAROL),
        ProvenanceView(),
        sources=(_claimed_release(elsewhere, symbols),),
        targets=(_claimed_release(copy, copied),),
        pairs=infer_pairs((symbols,), (copied,)),
        interfaces={elsewhere.uri: symbols, copy.uri: copied},
    ).claim.uri
    base = (
        "workspace",
        "--kind",
        "factored",
        "--from",
        factoring.old,
        "--to",
        factoring.new,
        "--witness",
        factoring.derivation,
        *TRUST,
    )
    status, _, err = qvr(capsys, *base, "--witness", unrelated)
    assert status == 1
    assert f"workspace-witness-irrelevant: witness {unrelated} relates no" in err
    endorsement = next(
        item.ref.uri
        for item in ProvenanceView().endorsements(BOB)
        if item.subject.uri == factoring.derivation
    )
    session.did = BOB
    assert qvr(capsys, "revoke", endorsement, "--reason", "premature")[0] == 0
    session.did = ALICE
    status, _, err = qvr(capsys, *base)
    assert status == 1
    assert f"workspace-witness-unestablished: witness {factoring.derivation}" in err


def test_image_under_membership(
    session: Session,
    network: FakeNetwork,
    factoring: Factoring,
    capsys: pytest.CaptureFixture[str],
) -> None:
    factoring.move_ccg(capsys, session)
    stray = _workspace(
        network,
        CAROL,
        [_publish(network, CAROL, _entry("tables", workspace="linking"))],
    )
    base = (
        "workspace",
        "--kind",
        "merged",
        "--from",
        factoring.old,
        "--to",
        factoring.new,
        "--witness",
        factoring.derivation,
        *TRUST,
    )
    status, _, err = qvr(capsys, *base)
    assert status == 1
    assert "workspace-kind: a merged workspace has two or more sources" in err
    status, _, err = qvr(capsys, *base, "--from", stray)
    assert status == 1
    assert "workspace-not-an-image: no member of " in err
    assert f"{CAROL}/{WORKSPACE_RELEASE_COLLECTION}/linking:0.1.0 relates" in err


def test_gathered_member_history(
    session: Session,
    network: FakeNetwork,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A package of no workspace moves into the one that gathers it."""
    alone = _publish(network, BOB, _entry("ccg"))
    gathered = _publish(network, ALICE, _entry("ccg", "0.2.0", workspace="gathered"))
    reading = _publish(network, ALICE, _entry("reading", workspace="gathered"))
    session.did = ALICE
    moved = qvr(capsys, "move", "gathered/ccg", "--from", "@bob.test/ccg", *TRUST)
    assert moved[0] == 0
    claim = _only(network, ALICE, SUCCESSION_COLLECTION)
    endorse(network.repository(BOB), ProvenanceView(), claim)
    target = _workspace(network, ALICE, [gathered, reading], name="gathered")
    base = (
        "workspace",
        "--kind",
        "gathered",
        "--from",
        "@bob.test/ccg@0.1.0",
        "--to",
        target,
        *TRUST,
    )
    status, _, err = qvr(capsys, *base)
    assert status == 1
    assert (
        f"workspace-kind: target member {reading.uri} continues no "
        "source's lineage" in err
    )
    status, out, _ = qvr(
        capsys, *base, "--new", "@alice.test/gathered/reading@0.1.0", "--json"
    )
    assert status == 0
    claim = json.loads(out)["claim"]
    assert [
        (edge["source"]["uri"], edge["target"]["uri"], edge["via"])
        for edge in claim["members"]
    ] == [(alone.uri, gathered.uri, "lineage")]
    assert [item["uri"] for item in claim["new"]] == [reading.uri]


# -- source level: derive, publish, verify --source ----------------------------------

MODELS = {
    "models.core": """export define keep(x : Real) : Real !{} =
    return x + 1.0

export define tweak(x : Real) : Real !{} =
    return x * 2.0

export define gone() : Real !{} =
    return 0.0
""",
    "models.dir": "export index Dir = Fwd | Bwd\n",
}

CORE = {
    "core.main": """export define keep(x : Real) : Real !{} =
    return x + 1.0

export define tweak(x : Real) : Real !{} =
    return x * 3.0

export define fwd() : Real !{} =
    return 1.0
""",
}


def _release(
    network: FakeNetwork,
    tmp_path: Path,
    did: str,
    name: str,
    sources: dict[str, str],
) -> tuple[PublishedVersion, tuple[InterfaceSymbol, ...]]:
    working = tmp_path / f"{name}-src"
    write_package(
        working,
        package_manifest(name, "0.1.0", modules=tuple(sorted(sources))),
        sources,
    )
    commit_all(working, f"{name} 0.1.0", tag="v0.1.0")
    url = bare_clone(working, tmp_path / f"{name}.git")
    publish_record(
        f"at://{did}",
        url,
        "v0.1.0",
        cache_at(tmp_path, "publisher"),
        repository=network.repository(did),
    )
    release = Publisher(network.repository(did)).version(
        PackageName(member=name), Version.parse("0.1.0")
    )
    symbols = package_version_interface(
        working, cache_at(tmp_path, f"{name}-interface")
    ).interface.symbols
    return release, symbols


def test_derive_and_publish(
    session: Session,
    network: FakeNetwork,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    models, source = _release(network, tmp_path, ALICE, "models", MODELS)
    core, target = _release(network, tmp_path, BOB, "core", CORE)
    cache = ("--cache", str(tmp_path / "builds"))
    draft = tmp_path / "split.json"
    status, out, _ = qvr(
        capsys,
        "derive",
        "--from",
        "@alice.test/models@0.1.0",
        "--to",
        "@bob.test/core@0.1.0",
        "--draft",
        str(draft),
        *cache,
    )
    assert status == 0
    paths = sorted(item.path for item in source)
    unaccounted = [path for path in paths if path != "models.core.keep"]
    assert out == (
        f"models 0.1.0: {len(paths)} exports, 1 related (1 same or renamed), "
        f"{len(unaccounted)} unaccounted\n"
        "  unaccounted: "
        + ", ".join(unaccounted[:5])
        + (", ..." if len(unaccounted) > 5 else "")
        + "\n"
        f"wrote {draft}; pair or drop each symbol it lists under unaccounted "
        f"(by release and path), then run qvr provenance publish {draft}\n"
    )
    value = json.loads(draft.read_text())
    assert [
        (pair["source"]["path"], pair["target"]["path"], pair["relation"])
        for pair in value["pairs"]
    ] == [("models.core.keep", "core.main.keep", "same")]
    targets_left = sorted(item.path for item in target if item.path != "core.main.keep")
    assert value["unaccounted"] == {
        "sources": [{"release": 0, "name": "models 0.1.0", "paths": unaccounted}],
        "targets": [{"release": 0, "name": "core 0.1.0", "paths": targets_left}],
    }
    tweak = (
        next(item for item in source if item.path == "models.core.tweak"),
        next(item for item in target if item.path == "core.main.tweak"),
    )
    level = change_level(*tweak)
    # The author writes symbols by release and path; publish reads the rest.
    adapted = {
        "source": {"release": 0, "path": "models.core.tweak"},
        "target": {"release": 0, "path": "core.main.tweak"},
        "relation": "adapted",
        "change": level,
    }
    drops = [
        {"symbol": {"release": 0, "path": path}, "reason": "not carried on"}
        for path in unaccounted
        if path != "models.core.tweak"
    ]
    good = {
        **value,
        "pairs": [*value["pairs"], adapted],
        "dropped": drops,
        "complete": [0],
        "unaccounted": {"sources": [], "targets": []},
    }
    session.did = BOB
    draft_refusals: dict[str, str] = {
        "provenance-draft-unaccounted": json.dumps(
            {**good, "unaccounted": value["unaccounted"]}
        ),
        "provenance-draft-unknown-path": json.dumps(
            {
                **good,
                "pairs": [
                    *value["pairs"],
                    {**adapted, "target": {"release": 0, "path": "core.main.twerk"}},
                ],
            }
        ),
    }
    for code, mutated in draft_refusals.items():
        draft.write_text(mutated)
        status, _, err = qvr(capsys, "publish", str(draft), *cache, *TRUST)
        assert status == 1, code
        assert err.startswith(f"qvr provenance: {code}: "), (code, err)
    draft.write_text(draft_refusals["provenance-draft-unaccounted"])
    assert (
        "models 0.1.0: models.core.gone"
        in qvr(capsys, "publish", str(draft), *cache, *TRUST)[2]
    )
    kept = value["pairs"][0]
    other_level = next(item for item in ("patch", "minor", "major") if item != level)
    mutations: dict[str, str] = {
        "provenance-label-false": json.dumps(
            {
                **good,
                "pairs": [{**kept, "relation": "renamed"}, adapted],
            }
        ),
        "provenance-change-false": json.dumps(
            {
                **good,
                "pairs": [kept, {**adapted, "change": other_level}],
            }
        ),
        "provenance-kind-change": json.dumps(
            {
                **good,
                "pairs": [
                    kept,
                    adapted,
                    {
                        "source": {"release": 0, "path": "models.dir.Fwd"},
                        "target": {"release": 0, "path": "core.main.fwd"},
                        "relation": "adapted",
                        "change": "major",
                    },
                ],
                "dropped": [
                    drop for drop in drops if drop["symbol"]["path"] != "models.dir.Fwd"
                ],
            }
        ),
        "provenance-hidden-identity": json.dumps({**good, "pairs": [adapted]}),
        "provenance-unknown-symbol": json.dumps(
            {
                **good,
                "pairs": [
                    {
                        **kept,
                        "source": {**kept["source"], "path": "models.core.nothing"},
                    },
                    adapted,
                ],
            }
        ),
        "provenance-drop-conflict": json.dumps(
            {
                **good,
                "dropped": [
                    *drops,
                    {"symbol": kept["source"], "reason": "both kept and dropped"},
                ],
            }
        ),
        "provenance-incomplete": json.dumps({**good, "dropped": drops[1:]}),
        "provenance-stale-ref": json.dumps(
            {
                **good,
                "sources": [
                    {
                        **good["sources"][0],
                        "ref": {**good["sources"][0]["ref"], "cid": "bafystale"},
                    }
                ],
            }
        ),
        "provenance-exports-mismatch": json.dumps(
            {
                **good,
                "targets": [
                    {**good["targets"][0], "exports": {"count": 1, "digest": "0" * 64}}
                ],
            }
        ),
    }
    session.did = BOB
    for code, mutated in mutations.items():
        draft.write_text(mutated)
        status, _, err = qvr(capsys, "publish", str(draft), *cache, *TRUST)
        assert status == 1, code
        assert err.startswith(f"qvr provenance: {code}: "), (code, err)
        assert f"\n  {code}: " in err
    session.did = ALICE
    draft.write_text(json.dumps(good))
    status, _, err = qvr(capsys, "publish", str(draft), *cache, *TRUST)
    assert status == 1
    assert err.startswith("qvr provenance: provenance-not-author: ")
    session.did = BOB
    status, out, _ = qvr(capsys, "publish", str(draft), "--dry-run", *cache, *TRUST)
    assert (status, out.splitlines()[0]) == (0, "would claim")
    assert network.keys(BOB, DERIVATION_COLLECTION) == ()
    status, out, _ = qvr(capsys, "publish", str(draft), *cache, *TRUST)
    assert status == 0
    claim = _only(network, BOB, DERIVATION_COLLECTION)
    assert out == (
        f"claimed {claim}\n"
        "alice.test endorses it with:\n"
        f"  qvr provenance endorse {claim}\n"
    )
    assert qvr(capsys, "verify", claim, "--source", *cache, *TRUST)[0] == 3
    session.did = ALICE
    assert qvr(capsys, "endorse", claim, "--source", *cache, *TRUST)[0] == 0
    assert qvr(capsys, "verify", claim, "--source", *cache, *TRUST)[0] == 0
    status, out, _ = qvr(capsys, "show", "@alice.test/models", "--components", *TRUST)
    assert status == 0
    assert (
        f"derived into:\n  {claim} (established): models 0.1.0 -> core 0.1.0\n" in out
    )
    assert (
        f"    coverage of models 0.1.0: {len(paths)} of {len(paths)} exports\n" in out
    )
    assert (
        f"  {models.uri} models.core.tweak -> {core.uri} core.main.tweak  adapted\n"
        in out
    )
    assert "derived from: (none)\n" in out


def test_verify_source_reports_continuity(
    session: Session,
    network: FakeNetwork,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A package that moved repositories with its history reports it continues."""
    old = tmp_path / "old"
    write_package(
        old, package_manifest("grammar", "0.1.0", modules=("grammar",)), {"grammar": ""}
    )
    first = commit_all(old, "grammar 0.1.0")
    old_url = bare_clone(old, tmp_path / "old.git")
    new = tmp_path / "new"
    subprocess.run(["git", "clone", "-q", old_url, str(new)], check=True)
    (new / "NOTES.md").write_text("moved\n")
    second = commit_all(new, "move")
    new_url = bare_clone(new, tmp_path / "new.git")
    _publish(network, BOB, _entry("grammar", url=old_url, commit=first))
    _publish(network, ALICE, _entry("grammar", url=old_url, commit=first))
    _publish(network, ALICE, _entry("grammar", "0.2.0", url=new_url, commit=second))
    assert (
        qvr(
            capsys,
            "move",
            "grammar",
            "--from",
            "@bob.test",
            "--republish",
            "0.1.0",
            *TRUST,
        )[0]
        == 0
    )
    claim = _only(network, ALICE, SUCCESSION_COLLECTION)
    endorse(network.repository(BOB), ProvenanceView(), claim)
    cache = ("--cache", str(tmp_path / "builds"))
    status, out, _ = qvr(capsys, "verify", claim, "--source", *cache, *TRUST)
    assert status == 0
    assert (
        f"  history continues: {first[:12]} from {old_url} is an ancestor of "
        f"{second[:12]} in {new_url}\n"
    ) in out
    assert git(new, "rev-parse", "HEAD").strip() == second
    status, out, _ = qvr(
        capsys,
        "attest",
        claim,
        "--verdict",
        "attests",
        "--check-content",
        "--index",
        INDEX,
        *cache,
        *TRUST,
    )
    assert status == 0
    attestation = out.splitlines()[-1].removeprefix("recorded attests with ")
    value = network.value(INDEX_DID, ATTESTATION_COLLECTION, rkey_of(attestation))
    assert value["checks"] == ["records", "content", "continuity"]


def test_rewritten_history_declares_no_continuity(
    session: Session,
    network: FakeNetwork,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A repository that rewrote the history reports no continuity and no check."""
    old = tmp_path / "old"
    write_package(
        old, package_manifest("grammar", "0.1.0", modules=("grammar",)), {"grammar": ""}
    )
    first = commit_all(old, "grammar 0.1.0")
    old_url = bare_clone(old, tmp_path / "old.git")
    new = tmp_path / "new"
    write_package(
        new, package_manifest("grammar", "0.2.0", modules=("grammar",)), {"grammar": ""}
    )
    second = commit_all(new, "grammar, history rewritten")
    new_url = bare_clone(new, tmp_path / "new.git")
    _publish(network, BOB, _entry("grammar", url=old_url, commit=first))
    _publish(network, ALICE, _entry("grammar", url=old_url, commit=first))
    _publish(network, ALICE, _entry("grammar", "0.2.0", url=new_url, commit=second))
    assert (
        qvr(
            capsys,
            "move",
            "grammar",
            "--from",
            "@bob.test",
            "--republish",
            "0.1.0",
            *TRUST,
        )[0]
        == 0
    )
    claim = _only(network, ALICE, SUCCESSION_COLLECTION)
    cache = ("--cache", str(tmp_path / "builds"))
    status, out, _ = qvr(
        capsys,
        "attest",
        claim,
        "--verdict",
        "attests",
        "--for",
        "bob.test",
        "--check-content",
        "--index",
        INDEX,
        *cache,
        *TRUST,
    )
    assert status == 0
    assert "  history does not continue: " in out
    attestation = out.splitlines()[-1].removeprefix("recorded attests with ")
    value = network.value(INDEX_DID, ATTESTATION_COLLECTION, rkey_of(attestation))
    assert value["checks"] == ["records", "content"]
    status, out, _ = qvr(capsys, "verify", claim, "--source", *cache, *TRUST)
    assert status == 0 and "history does not continue" in out


@pytest.mark.parametrize(
    "arguments",
    [
        ("attest", "at://did:plc:alice/dev.quivers.package.succession/x"),
        ("revoke", "at://did:plc:alice/dev.quivers.package.succession/x"),
        ("workspace", "--kind", "split", "--from", "a", "--to", "b"),
        ("show", "@alice.test/timecourse", "--format", "yaml"),
    ],
)
def test_malformed_invocations_exit_two(arguments: tuple[str, ...]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["provenance", *arguments])
    assert exited.value.code == 2


# -- file sources --------------------------------------------------------------------


def _notes(tmp_path: Path) -> tuple[str, str]:
    """A repository holding a file the targets were derived from."""
    working = tmp_path / "notes-src"
    working.mkdir()
    (working / "rules.md").write_text("# Rules\n\nkeep, tweak, fwd\n")
    commit = commit_all(working, "rules")
    return bare_clone(working, tmp_path / "notes.git"), commit


def test_a_claim_from_files_only(
    session: Session,
    network: FakeNetwork,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    core, target = _release(network, tmp_path, BOB, "core", CORE)
    url, commit = _notes(tmp_path)
    cache = ("--cache", str(tmp_path / "builds"))
    draft = tmp_path / "files.json"
    status, out, _ = qvr(
        capsys,
        "derive",
        "--from-file",
        f"{url}@{commit}:rules.md",
        "--to",
        "@bob.test/core@0.1.0",
        "--draft",
        str(draft),
        *cache,
    )
    assert status == 0
    blob = git(tmp_path / "notes-src", "rev-parse", f"{commit}:rules.md").strip()
    assert out.startswith(
        f"{url}@{commit}:rules.md: blob {blob[:12]}, "
        f"{len(target)} target symbols drafted as derived from it\n"
    )
    value = json.loads(draft.read_text())
    assert value["sources"] == []
    assert value["fileSources"] == [
        {"git": url, "commit": commit, "path": "rules.md", "blob": blob}
    ]
    assert sorted(item["target"]["path"] for item in value["fromFiles"]) == sorted(
        item.path for item in target
    )
    assert {item["file"] for item in value["fromFiles"]} == {0}
    assert value["unaccounted"] == {
        "sources": [],
        "targets": [{"release": 0, "name": "core 0.1.0", "paths": []}],
    }
    session.did = BOB
    status, out, _ = qvr(capsys, "publish", str(draft), *cache, *TRUST)
    assert status == 0
    claim = _only(network, BOB, DERIVATION_COLLECTION)
    assert out == f"claimed {claim}\n"
    assert qvr(capsys, "verify", claim, "--source", *cache, *TRUST) == (
        0,
        f"{claim}: established\n",
        "",
    )
    status, out, _ = qvr(capsys, "verify", claim, *TRUST)
    assert (status, out) == (
        0,
        f"{claim}: established\n  warning: 1 file sources not checked at record "
        "level; verify --source reads their blobs\n",
    )
    rkey = rkey_of(claim)
    value = network.value(BOB, DERIVATION_COLLECTION, rkey)
    files = value["fileSources"]
    assert isinstance(files, list) and isinstance(files[0], dict)
    network.put(
        BOB,
        DERIVATION_COLLECTION,
        rkey,
        {**value, "fileSources": [{**files[0], "blob": "0" * 40}]},
    )
    status, out, _ = qvr(capsys, "verify", claim, "--source", *cache, *TRUST)
    assert status == 1
    assert f"  provenance-stale-ref: {url}@{commit}:rules.md is blob {blob}" in out
    network.put(
        BOB,
        DERIVATION_COLLECTION,
        rkey,
        {**value, "fileSources": [{**files[0], "git": str(tmp_path / "gone.git")}]},
    )
    status, _, err = qvr(capsys, "verify", claim, "--source", *cache, *TRUST)
    assert status == 1
    assert err.startswith("qvr provenance: provenance-file-unreachable: ")


def test_a_claim_from_releases_and_files(
    session: Session,
    network: FakeNetwork,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _release(network, tmp_path, ALICE, "models", MODELS)
    _release(network, tmp_path, BOB, "core", CORE)
    url, commit = _notes(tmp_path)
    cache = ("--cache", str(tmp_path / "builds"))
    draft = tmp_path / "both.json"
    status, _, _ = qvr(
        capsys,
        "derive",
        "--from",
        "@alice.test/models@0.1.0",
        "--from-file",
        f"{url}@{commit}:rules.md",
        "--to",
        "@bob.test/core@0.1.0",
        "--draft",
        str(draft),
        *cache,
    )
    assert status == 0
    value = json.loads(draft.read_text())
    assert [pair["target"]["path"] for pair in value["pairs"]] == ["core.main.keep"]
    assert sorted(item["target"]["path"] for item in value["fromFiles"]) == [
        "core.main.fwd",
        "core.main.tweak",
    ]
    assert value["unaccounted"]["targets"] == [
        {"release": 0, "name": "core 0.1.0", "paths": []}
    ]
    session.did = BOB
    status, _, err = qvr(capsys, "publish", str(draft), *cache, *TRUST)
    assert status == 1 and "provenance-draft-unaccounted" in err
    draft.write_text(
        json.dumps({**value, "unaccounted": {"sources": [], "targets": []}})
    )
    status, out, _ = qvr(capsys, "publish", str(draft), *cache, *TRUST)
    assert status == 0
    claim = _only(network, BOB, DERIVATION_COLLECTION)
    assert out == (
        f"claimed {claim}\nalice.test endorses it with:\n"
        f"  qvr provenance endorse {claim}\n"
    )
    assert qvr(capsys, "verify", claim, "--source", *cache, *TRUST)[0] == 3


def test_a_derivation_needs_a_source(
    session: Session, network: FakeNetwork, capsys: pytest.CaptureFixture[str]
) -> None:
    status, _, err = qvr(capsys, "derive", "--to", "@bob.test/core@0.1.0")
    assert status == 1
    assert err.startswith("qvr provenance: provenance-no-sources: ")


def test_an_unresolvable_file_source(
    session: Session,
    network: FakeNetwork,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _release(network, tmp_path, BOB, "core", CORE)
    url, commit = _notes(tmp_path)
    cache = ("--cache", str(tmp_path / "builds"))
    for text in (
        f"{url}@{commit}:missing.md",
        f"{url}@{'f' * 40}:rules.md",
        f"{tmp_path / 'gone.git'}@{commit}:rules.md",
        f"{url}:rules.md",
    ):
        status, _, err = qvr(
            capsys,
            "derive",
            "--from-file",
            text,
            "--to",
            "@bob.test/core@0.1.0",
            *cache,
        )
        assert status == 1, text
        assert err.startswith("qvr provenance: provenance-file-unresolved: "), (
            text,
            err,
        )
