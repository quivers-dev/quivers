"""Derivation and workspace derivation claims on the fake network.

Version and workspace release records are real records on the fake PDS; the
interfaces of the releases are fixed symbol tables, so the record-level and
source-level checks run over exactly the symbols each test states.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from quivers.packages.atindex import Publisher, PublishedVersion
from quivers.packages.atlineage import (
    ProvenanceAuthoringError,
    ProvenanceView,
    attest,
    claim_succession,
    endorse,
    revoke,
    trust_set,
)
from quivers.packages.atnames import (
    DERIVATION_COLLECTION,
    WORKSPACE_COLLECTION,
    WORKSPACE_DERIVATION_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    PackageName,
    package_uri,
)
from quivers.packages.atprovenance import (
    derivation_establishment,
    derivation_record,
    derivation_statuses,
    parse_derivation,
    parse_workspace_derivation,
    publish_derivation,
    publish_workspace_derivation,
    read_derivation,
    workspace_derivation_record,
    workspace_establishment,
    workspace_members,
)
from quivers.packages.atrepo import JsonObject
from quivers.packages.index import IndexEntry
from quivers.packages.interface import InterfaceSymbol
from quivers.packages.lineage import StrongRef, rkey_of
from quivers.packages.lockfile import LockedModule
from quivers.packages.manifest import parse_manifest
from quivers.packages.provenance import (
    ClaimRelease,
    Drop,
    Export,
    MemberEdge,
    Pair,
    Symbol,
    export_digest,
    infer_pairs,
    module_of,
)
from quivers.packages.versions import Version
from tests.packages._lexicons import assert_valid, content_cid
from tests.packages._network import (
    ALICE,
    BOB,
    CAROL,
    INDEX_DID,
    FakeNetwork,
    fake_network,
)

pytest.importorskip("lairs.atproto")

TRUST = (INDEX_DID,)


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


def _symbol(path: str, kind: str, identity: str, *, type: str = "t") -> InterfaceSymbol:
    return InterfaceSymbol(
        path=path,
        kind=kind,
        module=module_of(path, kind),
        identity=identity,
        body=identity,
        type=type,
    )


SOURCE = (
    _symbol("response_models.likelihood.Problem", "family", "P"),
    _symbol("response_models.likelihood.reading", "computation", "R"),
    _symbol("response_models.likelihood.noise", "computation", "N"),
)
READING = (
    _symbol("reading.models.Problem", "family", "P"),
    _symbol("reading.models.read", "computation", "R"),
)
NOISE = (_symbol("noise.models.noise", "computation", "N"),)


def _entry(name: str, version: str = "0.1.0", workspace: str = "") -> IndexEntry:
    return IndexEntry(
        name=name,
        workspace=workspace,
        version=Version.parse(version),
        url=f"https://example.org/{name}.git",
        commit="a" * 40,
        modules=(LockedModule(path=f"{name}.core", core="c0", interface="1f"),),
    )


def _publish(
    network: FakeNetwork,
    did: str,
    name: str,
    version: str = "0.1.0",
    workspace: str = "",
) -> PublishedVersion:
    return Publisher(network.repository(did)).publish(_entry(name, version, workspace))


def _claimed(
    release: PublishedVersion, symbols: tuple[InterfaceSymbol, ...]
) -> ClaimRelease:
    return ClaimRelease(
        ref=StrongRef(uri=release.uri, cid=release.cid),
        name=release.entry.name,
        version=release.entry.version.render(),
        exports=export_digest(Export.of(symbol) for symbol in symbols),
    )


class Split:
    """Bob's response_models split by Alice into reading and noise."""

    def __init__(self, network: FakeNetwork, workspace: str = "") -> None:
        self.source = _publish(network, BOB, "response_models", workspace=workspace)
        self.reading = _publish(network, ALICE, "reading", workspace=workspace)
        self.noise = _publish(network, ALICE, "noise", workspace=workspace)
        self.interfaces = {
            self.source.uri: SOURCE,
            self.reading.uri: READING,
            self.noise.uri: NOISE,
        }

    @property
    def sources(self) -> tuple[ClaimRelease, ...]:
        return (_claimed(self.source, SOURCE),)

    @property
    def targets(self) -> tuple[ClaimRelease, ...]:
        return (_claimed(self.reading, READING), _claimed(self.noise, NOISE))

    def pairs(self) -> tuple[Pair, ...]:
        return infer_pairs((SOURCE,), (READING, NOISE))


def _publish_split(
    network: FakeNetwork, split: Split, **fields: tuple[int, ...]
) -> str:
    claim = publish_derivation(
        network.repository(ALICE),
        ProvenanceView(),
        sources=split.sources,
        targets=split.targets,
        pairs=split.pairs(),
        complete=fields.get("complete", (0,)),
        interfaces=split.interfaces,
    )
    return claim.claim.uri


def test_records_validate_and_round_trip() -> None:
    reference = StrongRef(
        uri=f"at://{BOB}/dev.quivers.package.version/response_models:0.1.0",
        cid=content_cid({"v": 1}),
    )
    release = ClaimRelease(
        ref=reference,
        name="response_models",
        version="0.1.0",
        exports=export_digest(Export.of(symbol) for symbol in SOURCE),
    )
    pair = infer_pairs((SOURCE,), (READING,))[0]
    drop = Drop(
        symbol=Symbol.of(0, Export.of(SOURCE[2])),
        reason="moved to noise",
        superseded_by=(Symbol.of(0, Export.of(READING[1])),),
    )
    value = derivation_record(
        sources=(release,),
        targets=(release,),
        pairs=(pair,),
        dropped=(drop,),
        complete=(0,),
    )
    assert_valid(DERIVATION_COLLECTION, value)
    claim = StrongRef(
        uri=f"at://{ALICE}/{DERIVATION_COLLECTION}/3k", cid=content_cid(value)
    )
    parsed = parse_derivation(claim, value)
    assert (
        parsed.pairs == (pair,) and parsed.dropped == (drop,) and parsed.author == ALICE
    )
    edge = MemberEdge(source=reference, target=reference, via="lineage")
    workspace = workspace_derivation_record(
        "factored", (reference,), reference, witnesses=(claim,), members=(edge,)
    )
    assert_valid(WORKSPACE_DERIVATION_COLLECTION, workspace)
    read = parse_workspace_derivation(claim, workspace)
    assert read.members == (edge,) and read.witnesses == (claim,)


def test_a_split_is_established_by_the_source_owner(network: FakeNetwork) -> None:
    split = Split(network)
    uri = _publish_split(network, split)
    assert read_derivation(ProvenanceView(), uri).parties() == (BOB,)
    assert derivation_establishment(ProvenanceView(), uri, TRUST).state == "claimed"
    endorse(network.repository(BOB), ProvenanceView(), uri)
    found = derivation_establishment(
        ProvenanceView(), uri, TRUST, interfaces=split.interfaces
    )
    assert found.state == "established"
    (status,) = derivation_statuses(ProvenanceView(), [split.reading.uri], TRUST)
    assert status.claim.claim.uri == uri and status.establishment.established
    (from_source,) = derivation_statuses(ProvenanceView(), [split.source.uri], TRUST)
    assert from_source.claim.claim.uri == uri


def test_an_edited_derivation_loses_its_endorsement(network: FakeNetwork) -> None:
    split = Split(network)
    uri = _publish_split(network, split)
    endorse(network.repository(BOB), ProvenanceView(), uri)
    rkey = rkey_of(uri)
    edited: JsonObject = {
        **network.value(ALICE, DERIVATION_COLLECTION, rkey),
        "note": "x",
    }
    network.put(ALICE, DERIVATION_COLLECTION, rkey, edited)
    assert derivation_establishment(ProvenanceView(), uri, TRUST).state == "claimed"


def test_a_dispute_unestablishes_a_derivation(network: FakeNetwork) -> None:
    split = Split(network)
    uri = _publish_split(network, split)
    endorse(network.repository(BOB), ProvenanceView(), uri)
    attest(
        network.repository(INDEX_DID),
        ProvenanceView(),
        uri,
        "disputes",
        reason="review",
    )
    assert derivation_establishment(ProvenanceView(), uri, TRUST).state == "disputed"


def test_publish_refuses_an_inconsistent_derivation(network: FakeNetwork) -> None:
    split = Split(network)
    pairs = split.pairs()
    wrong = pairs[0].with_(relation="adapted", change="patch")
    with pytest.raises(ProvenanceAuthoringError, match="provenance-label-false"):
        publish_derivation(
            network.repository(ALICE),
            ProvenanceView(),
            sources=split.sources,
            targets=split.targets,
            pairs=(wrong, *pairs[1:]),
        )
    with pytest.raises(ProvenanceAuthoringError, match="provenance-hidden-identity"):
        publish_derivation(
            network.repository(ALICE),
            ProvenanceView(),
            sources=split.sources,
            targets=split.targets,
            pairs=pairs[1:],
            interfaces=split.interfaces,
        )
    with pytest.raises(ProvenanceAuthoringError, match="provenance-not-author"):
        publish_derivation(
            network.repository(CAROL),
            ProvenanceView(),
            sources=split.sources,
            targets=split.targets,
            pairs=pairs,
        )
    assert network.keys(ALICE, DERIVATION_COLLECTION) == ()


def test_coverage_counts_only_established_claims(network: FakeNetwork) -> None:
    split = Split(network)
    pairs = split.pairs()
    noise_pair = next(
        pair for pair in pairs if pair.target.path == "noise.models.noise"
    )
    reading_pairs = tuple(pair for pair in pairs if pair != noise_pair)
    first = publish_derivation(
        network.repository(ALICE),
        ProvenanceView(),
        sources=split.sources,
        targets=(split.targets[1],),
        pairs=(noise_pair.with_(target=noise_pair.target.with_(release=0)),),
    )
    with pytest.raises(ProvenanceAuthoringError, match="provenance-incomplete"):
        publish_derivation(
            network.repository(ALICE),
            ProvenanceView(),
            sources=split.sources,
            targets=(split.targets[0],),
            pairs=reading_pairs,
            complete=(0,),
            trust=TRUST,
        )
    endorse(network.repository(BOB), ProvenanceView(), first.claim.uri)
    second = publish_derivation(
        network.repository(ALICE),
        ProvenanceView(),
        sources=split.sources,
        targets=(split.targets[0],),
        pairs=reading_pairs,
        complete=(0,),
        trust=TRUST,
    )
    endorse(network.repository(BOB), ProvenanceView(), second.claim.uri)
    assert derivation_establishment(
        ProvenanceView(), second.claim.uri, TRUST
    ).established
    revocation_target = next(
        item.ref.uri
        for item in ProvenanceView().endorsements(BOB)
        if item.subject.uri == first.claim.uri
    )
    revoke(network.repository(BOB), ProvenanceView(), revocation_target, "mistaken")
    found = derivation_establishment(ProvenanceView(), second.claim.uri, TRUST)
    assert found.state == "inconsistent"
    assert [problem.code for problem in found.problems] == ["provenance-incomplete"]


def test_trust_set_follows_the_manifest(network: FakeNetwork) -> None:
    view = ProvenanceView()
    declared = parse_manifest(
        '[package]\nname = "app"\nversion = "0.1.0"\n\n'
        '[indexes]\nlab = "at://index.test"\n\n'
        '[dependencies]\nworlds = { version = "1.0.0", index = "lab" }\n'
    )
    assert trust_set(declared, view) == (INDEX_DID,)
    default = parse_manifest(
        '[package]\nname = "app"\nversion = "0.1.0"\n\n'
        '[indexes]\nlab = "at://index.test"\n\n'
        '[dependencies]\nworlds = { version = "1.0.0", index = "lab" }\n'
        'logic = { version = "1.0.0", index = "default" }\n'
    )
    assert trust_set(default, view) == ("did:plc:f5ikyd5ukm7tugfwrqb5mbpq", INDEX_DID)
    bare = parse_manifest('[package]\nname = "app"\nversion = "0.1.0"\n')
    assert trust_set(bare, view) == ()


# -- workspaces --------------------------------------------------------------------


def _workspace(
    network: FakeNetwork,
    did: str,
    members: list[PublishedVersion],
    version: str = "0.1.0",
) -> StrongRef:
    workspace: JsonObject = {
        "$type": WORKSPACE_COLLECTION,
        "name": "linking",
        "source": "https://example.org/linking.git",
        "registry": "",
        "createdAt": "2026-12-15T00:00:00Z",
    }
    network.put(did, WORKSPACE_COLLECTION, "linking", workspace)
    pinned = network.cid(did, WORKSPACE_COLLECTION, "linking")
    release: JsonObject = {
        "$type": WORKSPACE_RELEASE_COLLECTION,
        "workspace": {
            "uri": f"at://{did}/{WORKSPACE_COLLECTION}/linking",
            "cid": pinned,
        },
        "name": "linking",
        "version": version,
        "git": "https://example.org/linking.git",
        "commit": "b" * 40,
        "members": [
            {
                "package": {
                    "uri": package_uri(did_of_release(member), member.entry.identity()),
                    "cid": network.cid(
                        did_of_release(member),
                        "dev.quivers.package.package",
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
    rkey = f"linking:{version}"
    network.put(did, WORKSPACE_RELEASE_COLLECTION, rkey, release)
    return StrongRef(
        uri=f"at://{did}/{WORKSPACE_RELEASE_COLLECTION}/{rkey}",
        cid=network.cid(did, WORKSPACE_RELEASE_COLLECTION, rkey),
    )


def did_of_release(release: PublishedVersion) -> str:
    return release.uri.split("/")[2]


class Factoring:
    """Bob's linking workspace (response_models, ccg) factored into Alice's."""

    def __init__(self, network: FakeNetwork) -> None:
        self.split = Split(network, "linking")
        self.old_ccg = _publish(network, BOB, "ccg", workspace="linking")
        self.new_ccg = _publish(network, ALICE, "ccg", "0.2.0", "linking")
        ccg = PackageName(member="ccg", workspace="linking")
        succession = claim_succession(
            network.repository(ALICE),
            ProvenanceView(),
            package_uri(BOB, ccg),
            package_uri(ALICE, ccg),
        )
        endorse(network.repository(BOB), ProvenanceView(), succession.claim.uri)
        self.derivation = _publish_split(network, self.split)
        endorse(network.repository(BOB), ProvenanceView(), self.derivation)
        self.old = _workspace(network, BOB, [self.split.source, self.old_ccg])
        self.new = _workspace(
            network, ALICE, [self.split.reading, self.split.noise, self.new_ccg]
        )

    def witness(self) -> StrongRef:
        view = ProvenanceView()
        cid = view.cid(self.derivation)
        assert cid is not None
        return StrongRef(uri=self.derivation, cid=cid)


def test_a_factored_workspace_is_established(network: FakeNetwork) -> None:
    factoring = Factoring(network)
    members = workspace_members(ProvenanceView(), factoring.new.uri)
    assert {item.uri for item in members} == {
        factoring.split.reading.uri,
        factoring.split.noise.uri,
        factoring.new_ccg.uri,
    }
    claim = publish_workspace_derivation(
        network.repository(ALICE),
        ProvenanceView(),
        "factored",
        (factoring.old,),
        factoring.new,
        witnesses=(factoring.witness(),),
        trust=TRUST,
    )
    assert claim.members is not None
    assert {(edge.source.uri, edge.target.uri, edge.via) for edge in claim.members} == {
        (factoring.split.source.uri, factoring.split.reading.uri, "derivation"),
        (factoring.split.source.uri, factoring.split.noise.uri, "derivation"),
        (factoring.old_ccg.uri, factoring.new_ccg.uri, "lineage"),
    }
    uri = claim.claim.uri
    assert workspace_establishment(ProvenanceView(), uri, TRUST).state == "claimed"
    endorse(network.repository(BOB), ProvenanceView(), uri)
    assert workspace_establishment(ProvenanceView(), uri, TRUST).established


def test_factored_needs_an_established_witness(network: FakeNetwork) -> None:
    factoring = Factoring(network)
    with pytest.raises(ProvenanceAuthoringError, match="workspace-kind"):
        publish_workspace_derivation(
            network.repository(ALICE),
            ProvenanceView(),
            "factored",
            (factoring.old,),
            factoring.new,
            trust=TRUST,
        )
    endorsement = next(
        item.ref.uri
        for item in ProvenanceView().endorsements(BOB)
        if item.subject.uri == factoring.derivation
    )
    revoke(network.repository(BOB), ProvenanceView(), endorsement, "premature")
    with pytest.raises(ProvenanceAuthoringError, match="witness-unestablished"):
        publish_workspace_derivation(
            network.repository(ALICE),
            ProvenanceView(),
            "factored",
            (factoring.old,),
            factoring.new,
            witnesses=(factoring.witness(),),
            trust=TRUST,
        )
    assert network.keys(ALICE, WORKSPACE_DERIVATION_COLLECTION) == ()


def test_a_recorded_member_map_must_be_the_computed_one(network: FakeNetwork) -> None:
    factoring = Factoring(network)
    claim = publish_workspace_derivation(
        network.repository(ALICE),
        ProvenanceView(),
        "factored",
        (factoring.old,),
        factoring.new,
        witnesses=(factoring.witness(),),
        trust=TRUST,
    )
    endorse(network.repository(BOB), ProvenanceView(), claim.claim.uri)
    rkey = rkey_of(claim.claim.uri)
    value = network.value(ALICE, WORKSPACE_DERIVATION_COLLECTION, rkey)
    extra = {
        "source": {"uri": factoring.old_ccg.uri, "cid": factoring.old_ccg.cid},
        "target": {
            "uri": factoring.split.reading.uri,
            "cid": factoring.split.reading.cid,
        },
        "via": "derivation",
    }
    members = value["members"]
    assert isinstance(members, list | tuple)
    network.put(
        ALICE,
        WORKSPACE_DERIVATION_COLLECTION,
        rkey,
        {**value, "members": [*members, extra]},
    )
    found = workspace_establishment(ProvenanceView(), claim.claim.uri, TRUST)
    assert found.state == "inconsistent"
    assert [problem.code for problem in found.problems] == [
        "workspace-members-mismatch"
    ]


def test_a_dry_run_publishes_nothing(network: FakeNetwork) -> None:
    split = Split(network)
    draft = publish_derivation(
        network.repository(ALICE),
        ProvenanceView(),
        sources=split.sources,
        targets=split.targets,
        pairs=split.pairs(),
        dry_run=True,
    )
    assert draft.claim.cid == "" and len(draft.pairs) == 3
    assert network.keys(ALICE, DERIVATION_COLLECTION) == ()
    with pytest.raises(ProvenanceAuthoringError) as refused:
        publish_derivation(
            network.repository(ALICE),
            ProvenanceView(),
            sources=split.sources,
            targets=split.targets,
            pairs=split.pairs()[1:],
            interfaces=split.interfaces,
            dry_run=True,
        )
    assert [problem.code for problem in refused.value.problems] == [
        "provenance-hidden-identity"
    ]
