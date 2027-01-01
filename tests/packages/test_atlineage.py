"""Successions on the fake network: claims, endorsements, attestations, revocations.

Each test publishes real version records through `Publisher`, writes the
provenance records through the authoring functions (which the fake PDS
validates against the lexicons), and reads them back through a fresh
`ProvenanceView`, so every check runs over records as a PDS serves them.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest

from quivers.packages.atindex import Publisher, PublishedVersion
from quivers.packages.atlineage import (
    MATCHED_PAIR,
    CarriedRelease,
    ProvenanceAuthoringError,
    ProvenanceView,
    SuccessionClaim,
    attest,
    attestation_record,
    claim_parties,
    claim_succession,
    endorse,
    endorsement_record,
    parse_attestation,
    parse_endorsement,
    parse_revocation,
    parse_succession,
    read_succession,
    revocation_record,
    revoke,
    succession_record,
    successions,
)
from quivers.packages.atnames import (
    ENDORSEMENT_COLLECTION,
    SUCCESSION_COLLECTION,
    PackageName,
    package_uri,
)
from quivers.packages.index import IndexEntry
from quivers.packages.lineage import (
    LineageError,
    StrongRef,
    Succession,
    lineage_releases,
    lineages,
    rkey_of,
)
from quivers.packages.lockfile import LockedModule
from quivers.packages.versions import Version
from tests.packages._lexicons import assert_valid, content_cid
from tests.packages._network import (
    ALICE,
    BOB,
    CAROL,
    INDEX_DID,
    OTHER_INDEX_DID,
    FakeNetwork,
    fake_network,
)

pytest.importorskip("lairs.atproto")

TRUST = (INDEX_DID,)
TIMECOURSE = PackageName(member="timecourse")
OLD = package_uri(BOB, TIMECOURSE)
NEW = package_uri(ALICE, TIMECOURSE)


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


def _entry(version: str, *, commit: str = "a" * 40, core: str = "c0re") -> IndexEntry:
    return IndexEntry(
        name="timecourse",
        version=Version.parse(version),
        url="https://example.org/timecourse.git",
        commit=commit,
        modules=(LockedModule(path="timecourse.core", core=core, interface="1f"),),
    )


def _publish(
    network: FakeNetwork, did: str, *entries: IndexEntry
) -> list[PublishedVersion]:
    publisher = Publisher(network.repository(did))
    return [publisher.publish(entry) for entry in entries]


def _strong(release: PublishedVersion) -> StrongRef:
    return StrongRef(uri=release.uri, cid=release.cid)


def _moved(network: FakeNetwork) -> tuple[SuccessionClaim, list[PublishedVersion]]:
    """Bob's timecourse 0.1.0 and 0.2.0, moved to Alice, who republishes 0.2.0."""
    old = _publish(network, BOB, _entry("0.1.0"), _entry("0.2.0"))
    new = _publish(network, ALICE, _entry("0.2.0", commit="b" * 40), _entry("0.3.0"))
    claim = claim_succession(
        network.repository(ALICE),
        ProvenanceView(),
        OLD,
        NEW,
        republished={old[1].uri: _strong(new[0])},
        note="moved to the project account",
    )
    return claim, [*old, *new]


def _states(publication: str, trust: Iterable[str] = TRUST) -> list[str]:
    return [
        item.state
        for item in MATCHED_PAIR.statuses(publication, ProvenanceView(), trust)
    ]


def test_records_validate_against_lexicons() -> None:
    subject = StrongRef(
        uri=f"at://{ALICE}/{SUCCESSION_COLLECTION}/3kabc",
        cid=content_cid({"name": "bafyclaim"}),
    )
    release = StrongRef(
        uri=f"at://{BOB}/dev.quivers.package.version/x:0.1.0",
        cid=content_cid({"name": "bafyx"}),
    )
    succession = succession_record(
        StrongRef(uri=OLD, cid=content_cid({"name": "bafyold"})),
        StrongRef(uri=NEW, cid=content_cid({"name": "bafynew"})),
        [CarriedRelease(release=release, republished=release)],
        note="n",
    )
    assert_valid(SUCCESSION_COLLECTION, succession)
    assert_valid(ENDORSEMENT_COLLECTION, endorsement_record(subject, note="ok"))
    assert_valid(
        "dev.quivers.provenance.revocation", revocation_record(subject, "mistaken")
    )
    attestation = attestation_record(
        subject,
        "attests",
        stands_for=(BOB,),
        checks=("records",),
        checker="quivers",
        reason="account-lost",
    )
    assert_valid("dev.quivers.index.attestation", attestation)
    assert parse_succession(subject, succession).carried[0].republished == release
    assert parse_endorsement(subject, endorsement_record(subject)).subject == subject
    assert parse_revocation(subject, revocation_record(subject, "r")).reason == "r"
    parsed = parse_attestation(subject, attestation)
    assert parsed is not None and parsed.stands_for == (BOB,)
    assert parse_attestation(subject, {**attestation, "verdict": "abstains"}) is None
    assert claim_parties(subject.uri, succession) == (BOB,)


def test_unendorsed_succession_does_not_join(network: FakeNetwork) -> None:
    claim, _ = _moved(network)
    assert successions(NEW, ProvenanceView(), TRUST) == ()
    assert _states(NEW) == ["claimed"]
    endorse(network.repository(BOB), ProvenanceView(), claim.claim.uri)
    for start in (NEW, OLD):
        (found,) = successions(start, ProvenanceView(), TRUST)
        assert found.claim == claim.claim
        (evidence,) = found.evidence
        assert evidence.kind == "endorsement" and evidence.party == BOB


def test_an_established_move_joins_the_histories(network: FakeNetwork) -> None:
    claim, releases = _moved(network)
    endorse(network.repository(BOB), ProvenanceView(), claim.claim.uri)
    view = ProvenanceView()
    (lineage,) = lineages(successions(OLD, view, TRUST))
    assert lineage.publications == (OLD, NEW)
    found = lineage_releases(
        lineage,
        {uri: view.releases(uri) for uri in lineage.publications},
        lambda uri: uri,
    )
    assert [item.version.render() for item in found.versions] == [
        "0.1.0",
        "0.2.0",
        "0.3.0",
    ]
    second = found.version(Version.parse("0.2.0"))
    assert second is not None
    assert second.release.uri == releases[2].uri
    assert second.alternate is not None and second.alternate.uri == releases[1].uri


def test_read_succession_reads_without_trust(network: FakeNetwork) -> None:
    claim, releases = _moved(network)
    found = read_succession(ProvenanceView(), claim.claim.uri)
    assert found == claim.succession()
    assert found.evidence == ()
    assert found.pairs[0].successor.uri == releases[2].uri
    assert Succession.model_validate_json(found.model_dump_json()) == found


def test_endorsement_pins_the_claim_cid(network: FakeNetwork) -> None:
    claim, _ = _moved(network)
    endorse(network.repository(BOB), ProvenanceView(), claim.claim.uri)
    assert _states(NEW) == ["established"]
    rkey = rkey_of(claim.claim.uri)
    edited = {**network.value(ALICE, SUCCESSION_COLLECTION, rkey), "note": "edited"}
    network.put(ALICE, SUCCESSION_COLLECTION, rkey, edited)
    assert network.cid(ALICE, SUCCESSION_COLLECTION, rkey) != claim.claim.cid
    assert _states(NEW) == ["claimed"]
    assert successions(NEW, ProvenanceView(), TRUST) == ()


def test_revoked_endorsement(network: FakeNetwork) -> None:
    claim, _ = _moved(network)
    endorsement = endorse(network.repository(BOB), ProvenanceView(), claim.claim.uri)
    revoke(
        network.repository(BOB), ProvenanceView(), endorsement.ref.uri, "compromised"
    )
    assert _states(NEW) == ["revoked"]
    assert successions(OLD, ProvenanceView(), TRUST) == ()
    assert rkey_of(endorsement.ref.uri) in network.keys(BOB, ENDORSEMENT_COLLECTION)


def test_a_deleted_endorsement_establishes_nothing(network: FakeNetwork) -> None:
    claim, _ = _moved(network)
    endorsement = endorse(network.repository(BOB), ProvenanceView(), claim.claim.uri)
    network.delete(BOB, ENDORSEMENT_COLLECTION, rkey_of(endorsement.ref.uri))
    assert successions(NEW, ProvenanceView(), TRUST) == ()


def test_only_the_author_revokes(network: FakeNetwork) -> None:
    claim, _ = _moved(network)
    endorsement = endorse(network.repository(BOB), ProvenanceView(), claim.claim.uri)
    with pytest.raises(ProvenanceAuthoringError, match="only its author may revoke"):
        revoke(network.repository(ALICE), ProvenanceView(), endorsement.ref.uri, "no")
    revoke(network.repository(ALICE), ProvenanceView(), claim.claim.uri, "withdrawn")
    assert _states(NEW) == ["revoked"]


def test_attestation_needs_a_trusted_index(network: FakeNetwork) -> None:
    claim, _ = _moved(network)
    attest(
        network.repository(OTHER_INDEX_DID),
        ProvenanceView(),
        claim.claim.uri,
        "attests",
        stands_for=(BOB,),
        reason="account-lost",
    )
    assert successions(NEW, ProvenanceView(), TRUST) == ()
    attest(
        network.repository(INDEX_DID),
        ProvenanceView(),
        claim.claim.uri,
        "attests",
        stands_for=(BOB,),
        checks=("records",),
        reason="account-lost",
    )
    assert successions(NEW, ProvenanceView(), ()) == ()
    (found,) = successions(OLD, ProvenanceView(), TRUST)
    (evidence,) = found.evidence
    assert evidence.kind == "attestation" and evidence.party == BOB


def test_attest_refuses_a_stranger_and_a_standing_dispute(network: FakeNetwork) -> None:
    claim, _ = _moved(network)
    index = network.repository(INDEX_DID)
    with pytest.raises(ProvenanceAuthoringError, match="is not a party"):
        attest(index, ProvenanceView(), claim.claim.uri, "attests", stands_for=(CAROL,))
    with pytest.raises(ProvenanceAuthoringError, match="a dispute stands for no party"):
        attest(index, ProvenanceView(), claim.claim.uri, "disputes", stands_for=(BOB,))


def test_dispute_overrides_endorsement(network: FakeNetwork) -> None:
    claim, _ = _moved(network)
    endorse(network.repository(BOB), ProvenanceView(), claim.claim.uri)
    attest(
        network.repository(INDEX_DID),
        ProvenanceView(),
        claim.claim.uri,
        "disputes",
        reason="account-compromised",
    )
    assert _states(NEW) == ["disputed"]
    assert successions(NEW, ProvenanceView(), TRUST) == ()
    assert _states(NEW, trust=()) == ["established"]


def test_endorse_refuses_a_non_party(network: FakeNetwork) -> None:
    claim, _ = _moved(network)
    with pytest.raises(ProvenanceAuthoringError, match="is not a party"):
        endorse(network.repository(CAROL), ProvenanceView(), claim.claim.uri)
    network.put(
        CAROL, ENDORSEMENT_COLLECTION, "3kcarol", endorsement_record(claim.claim)
    )
    assert _states(NEW) == ["claimed"]


def test_two_successors_are_ambiguous(network: FakeNetwork) -> None:
    first, _ = _moved(network)
    _publish(network, CAROL, _entry("0.4.0"))
    second = claim_succession(
        network.repository(CAROL), ProvenanceView(), OLD, package_uri(CAROL, TIMECOURSE)
    )
    for claim in (first, second):
        endorse(network.repository(BOB), ProvenanceView(), claim.claim.uri)
    found = successions(OLD, ProvenanceView(), TRUST)
    assert len(found) == 2
    with pytest.raises(LineageError, match="package-succession-ambiguous"):
        lineages(found)


def test_claim_succession_refuses_what_cannot_hold(network: FakeNetwork) -> None:
    _publish(network, BOB, _entry("0.1.0"))
    with pytest.raises(ProvenanceAuthoringError, match="does not exist"):
        claim_succession(network.repository(ALICE), ProvenanceView(), OLD, NEW)
    with pytest.raises(ProvenanceAuthoringError, match="succession-same-publication"):
        claim_succession(network.repository(BOB), ProvenanceView(), OLD, OLD)
    _publish(network, ALICE, _entry("0.2.0"))
    stranger = StrongRef(
        uri=f"at://{CAROL}/dev.quivers.package.version/x:1.0.0", cid="c"
    )
    with pytest.raises(
        ProvenanceAuthoringError, match="not a release of the predecessor"
    ):
        claim_succession(
            network.repository(ALICE), ProvenanceView(), OLD, NEW, carried=[stranger]
        )
    assert network.keys(ALICE, SUCCESSION_COLLECTION) == ()


def test_a_package_moves_between_workspaces_of_one_account(
    network: FakeNetwork,
) -> None:
    """The mover publishes both, so its claim alone establishes the move."""
    before, after = (
        PackageName(member="timecourse", workspace=workspace)
        for workspace in ("signals", "recordings")
    )
    (old,) = _publish(network, ALICE, _entry("0.1.0").with_(workspace="signals"))
    _publish(network, ALICE, _entry("0.2.0").with_(workspace="recordings"))
    _publish(network, ALICE, _entry("0.1.0"))
    claim = claim_succession(
        network.repository(ALICE),
        ProvenanceView(),
        package_uri(ALICE, before),
        package_uri(ALICE, after),
    )
    assert [item.release.uri for item in claim.carried] == [old.uri]
    ends = (package_uri(ALICE, before), package_uri(ALICE, after))
    for start in ends:
        (found,) = successions(start, ProvenanceView(), TRUST)
        assert (found.predecessor, found.successor) == ends
    assert successions(NEW, ProvenanceView(), TRUST) == ()
    unrelated = Publisher(network.repository(ALICE)).version(
        TIMECOURSE, Version.parse("0.1.0")
    )
    with pytest.raises(
        ProvenanceAuthoringError, match="not a release of the predecessor"
    ):
        claim_succession(
            network.repository(ALICE),
            ProvenanceView(),
            package_uri(ALICE, before),
            package_uri(ALICE, after),
            carried=[_strong(unrelated)],
        )


def test_a_stale_pin_makes_the_claim_inconsistent(network: FakeNetwork) -> None:
    claim, _ = _moved(network)
    endorse(network.repository(BOB), ProvenanceView(), claim.claim.uri)
    rkey = rkey_of(claim.claim.uri)
    value = network.value(ALICE, SUCCESSION_COLLECTION, rkey)
    stale = {**value, "predecessor": {"uri": OLD, "cid": "bafystale"}}
    network.put(ALICE, SUCCESSION_COLLECTION, rkey, stale)
    (status,) = MATCHED_PAIR.statuses(NEW, ProvenanceView(), TRUST)
    assert status.state == "inconsistent"
    assert [problem.code for problem in status.establishment.problems] == [
        "succession-stale-ref"
    ]


def test_malformed_records_are_reported_not_raised(network: FakeNetwork) -> None:
    _moved(network)
    network.validate_writes = False
    network.put(
        ALICE, SUCCESSION_COLLECTION, "3kbroken", {"$type": SUCCESSION_COLLECTION}
    )
    view = ProvenanceView()
    assert [status.state for status in MATCHED_PAIR.statuses(NEW, view, TRUST)] == [
        "claimed"
    ]
    (problem,) = view.malformed
    assert problem.code == "provenance-malformed" and "3kbroken" in problem.message


class OneSided:
    """A second representation of moves: the successor's claim alone establishes it."""

    def successions(
        self, publication: str, view: ProvenanceView, trust: Iterable[str]
    ) -> tuple[Succession, ...]:
        return tuple(
            claim.succession()
            for claim in view.succession_claims(publication.split("/")[2])
            if claim.successor.uri == publication
        )

    def read(self, view: ProvenanceView, uri: str) -> Succession:
        return view.succession_claim(uri).succession()


def test_the_representation_of_moves_is_swappable(network: FakeNetwork) -> None:
    claim, _ = _moved(network)
    swapped = OneSided()
    assert successions(NEW, ProvenanceView(), TRUST) == ()
    found = successions(NEW, ProvenanceView(), TRUST, representation=swapped)
    assert found == (claim.succession(),)
    view = ProvenanceView()
    (lineage,) = lineages(found)
    versions = lineage_releases(
        lineage,
        {uri: view.releases(uri) for uri in lineage.publications},
        lambda uri: uri,
    ).versions
    assert [item.version.render() for item in versions] == ["0.1.0", "0.2.0", "0.3.0"]
    assert (
        read_succession(view, claim.claim.uri, representation=swapped)
        == claim.succession()
    )


def test_a_dry_run_checks_without_writing(network: FakeNetwork) -> None:
    _publish(network, BOB, _entry("0.1.0"))
    _publish(network, ALICE, _entry("0.2.0"))
    draft = claim_succession(
        network.repository(ALICE), ProvenanceView(), OLD, NEW, dry_run=True
    )
    assert draft.claim.cid == "" and draft.predecessor.uri == OLD
    assert network.keys(ALICE, SUCCESSION_COLLECTION) == ()
    stranger = StrongRef(
        uri=f"at://{CAROL}/dev.quivers.package.version/x:1.0.0", cid="c"
    )
    with pytest.raises(ProvenanceAuthoringError) as refused:
        claim_succession(
            network.repository(ALICE),
            ProvenanceView(),
            OLD,
            NEW,
            carried=[stranger],
            dry_run=True,
        )
    assert {problem.code for problem in refused.value.problems} == {
        "provenance-malformed",
        "succession-stale-ref",
    }
