"""The records accounts hold: listing, checking, renaming, and deleting them.

Every check is shown on records that satisfy it, in one coherent network, and on
the same network with one record changed, added, or deleted, which it must report.
Renames and deletions are planned and applied against the same fake accounts, and
the network is coherent afterwards.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

from quivers.cli import main  # noqa: E402
from quivers.packages import atindex, records  # noqa: E402
from quivers.packages._grant_requests import request_key  # noqa: E402
from quivers.packages.atindex import Grant, Publisher, grant_record  # noqa: E402
from quivers.packages.atlineage import (  # noqa: E402
    ProvenanceView,
    claim_succession,
    endorse,
    endorsement_record,
)
from quivers.packages.atnames import (  # noqa: E402
    COLLECTION,
    COLLECTIONS,
    ENDORSEMENT_COLLECTION,
    ENTRY_COLLECTION,
    METADATA_COLLECTION,
    PACKAGE_COLLECTION,
    PROFILE_COLLECTION,
    REQUEST_COLLECTION,
    SUCCESSION_COLLECTION,
    WORKSPACE_COLLECTION,
    WORKSPACE_ENTRY_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    WORKSPACE_REQUEST_COLLECTION,
    YANK_COLLECTION,
    PackageName,
    package_uri,
)
from quivers.packages.atrepo import JsonObject, actor_of  # noqa: E402
from quivers.packages.atworkspace import workspace_uri  # noqa: E402
from quivers.packages.git import GitCache  # noqa: E402
from quivers.packages.index import IndexEntry, PackageIndexError  # noqa: E402
from quivers.packages.lineage import StrongRef, rkey_of  # noqa: E402
from quivers.packages.record_plans import (  # noqa: E402
    RecordPlan,
    RecordPlanError,
    PackageRename,
    apply_plan,
    parse_plan,
    plan_deletion,
    plan_rename,
)
from quivers.packages.records import (  # noqa: E402
    FIELDS,
    RecordFinding,
    check_records,
    read_account,
    references,
)
from quivers.packages.versions import Version  # noqa: E402

from tests.packages._lexicons import lexicon  # noqa: E402
from tests.packages._network import (  # noqa: E402
    ALICE,
    BOB,
    CAROL,
    INDEX,
    INDEX_DID,
    OTHER_INDEX_DID,
    FakeNetwork,
    fake_network,
)
from tests.packages._records import (  # noqa: E402
    CREATED,
    publish_version,
    release_workspace,
    requirement,
    workspace_value,
)

WORLDS = PackageName(member="worlds", workspace="logics")
FRAMES = PackageName(member="frames", workspace="logics")
COUNTS = PackageName(member="counts")
OLD_FRAMES = PackageName(member="frames")
ACCOUNTS = ("alice.test", "bob.test", "index.test")


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    for fake in fake_network(monkeypatch, tmp_path):
        monkeypatch.setattr(
            atindex,
            "connect_owned_repository",
            lambda url, *, _fake=fake: _fake.repository(actor_of(url)),
        )
        yield fake


@pytest.fixture
def coherent(network: FakeNetwork) -> FakeNetwork:
    """A network with a record of nearly every collection, all of them in order.

    Alice releases the workspace ``logics``, whose ``frames`` needs ``worlds``
    and moved there from Bob. Bob publishes ``counts``. The index grants both
    names, and Bob has asked another index for his.
    """
    publish_version(network, BOB, OLD_FRAMES, "0.1.0")
    publish_version(network, BOB, COUNTS, "0.1.0")
    publish_version(network, ALICE, WORLDS, "0.1.0")
    publish_version(
        network, ALICE, FRAMES, "0.2.0", [requirement(ALICE, WORLDS, "0.1.0")]
    )
    release_workspace(
        network, ALICE, "logics", "0.1.0", {"worlds": "0.1.0", "frames": "0.2.0"}
    )
    for grant, collection in (
        (Grant(name="counts", subject=package_uri(BOB, COUNTS)), ENTRY_COLLECTION),
        (
            Grant(name="logics", subject=workspace_uri(ALICE, "logics")),
            WORKSPACE_ENTRY_COLLECTION,
        ),
    ):
        network.put(INDEX_DID, collection, grant.name, grant_record(grant))
    network.put(
        ALICE,
        METADATA_COLLECTION,
        WORLDS.key(),
        {"$type": METADATA_COLLECTION, "package": package_uri(ALICE, WORLDS)},
    )
    network.put(
        ALICE,
        PROFILE_COLLECTION,
        "self",
        {"$type": PROFILE_COLLECTION, "displayName": "Alice"},
    )
    Publisher(network.repository(ALICE)).yank(
        WORLDS, Version.parse("0.1.0"), yanked=False
    )
    claim = claim_succession(
        network.repository(ALICE),
        ProvenanceView(),
        package_uri(BOB, OLD_FRAMES),
        package_uri(ALICE, FRAMES),
    )
    endorse(network.repository(BOB), ProvenanceView(), claim.claim.uri)
    _request(network, BOB, OTHER_INDEX_DID, COUNTS)
    return network


def _request(network: FakeNetwork, did: str, index: str, name: PackageName) -> str:
    """Ask an index for a package's name."""
    uri = package_uri(did, name)
    key = request_key(index, uri)
    network.put(
        did,
        REQUEST_COLLECTION,
        key,
        {
            "$type": REQUEST_COLLECTION,
            "index": index,
            "package": {
                "uri": uri,
                "cid": network.cid(did, PACKAGE_COLLECTION, name.key()),
            },
            "createdAt": CREATED,
        },
    )
    return f"at://{did}/{REQUEST_COLLECTION}/{key}"


def _edit(
    network: FakeNetwork, did: str, collection: str, key: str, **fields: str
) -> str:
    """Change some fields of a record."""
    value = network.value(did, collection, key)
    network.put(did, collection, key, {**value, **fields})
    return f"at://{did}/{collection}/{key}"


def _check(*staged: str) -> tuple[RecordFinding, ...]:
    return check_records(ACCOUNTS, index=INDEX, staged=staged)


def test_coherent_records_have_no_finding(coherent: FakeNetwork) -> None:
    assert _check() == ()


def test_the_field_table_is_the_lexicons() -> None:
    """Mutation caught: a lexicon gaining, losing, or requiring another field."""
    assert set(FIELDS) == set(COLLECTIONS)
    for collection, (required, optional) in FIELDS.items():
        main_definition = lexicon(collection)["defs"]
        assert isinstance(main_definition, dict)
        definition = main_definition["main"]
        assert isinstance(definition, dict)
        record = definition["record"]
        assert isinstance(record, dict)
        defined = record["properties"]
        assert isinstance(defined, dict)
        assert {*required, *optional} == set(defined), collection
        needed = record.get("required", [])
        assert isinstance(needed, list)
        assert set(required) == set(needed), collection


# One change to the coherent network, with the code and the record it must report.

type Violation = Callable[[FakeNetwork], str]


def _unknown_collection(network: FakeNetwork) -> str:
    network.put(ALICE, "dev.quivers.package.note", "a", {"text": "old"})
    return f"at://{ALICE}/dev.quivers.package.note/a"


def _undefined_field(network: FakeNetwork) -> str:
    return _edit(network, ALICE, PROFILE_COLLECTION, "self", nickname="Al")


def _missing_field(network: FakeNetwork) -> str:
    network.put(ALICE, YANK_COLLECTION, "logics.frames:0.2.0", {"yanked": True})
    return f"at://{ALICE}/{YANK_COLLECTION}/logics.frames:0.2.0"


def _no_object(network: FakeNetwork) -> str:
    network.put(
        ALICE, METADATA_COLLECTION, "logics.frames", {"$type": METADATA_COLLECTION}
    )
    return f"at://{ALICE}/{METADATA_COLLECTION}/logics.frames"


def _key_disagrees(network: FakeNetwork) -> str:
    value = network.value(BOB, COLLECTION, "counts:0.1.0")
    network.put(BOB, COLLECTION, "counts:0.1.1", value)
    return f"at://{BOB}/{COLLECTION}/counts:0.1.1"


def _malformed_key(network: FakeNetwork) -> str:
    value = network.value(BOB, COLLECTION, "counts:0.1.0")
    network.put(BOB, COLLECTION, "counts@0.1.0", value)
    return f"at://{BOB}/{COLLECTION}/counts@0.1.0"


def _metadata_of_another(network: FakeNetwork) -> str:
    value = network.value(ALICE, METADATA_COLLECTION, WORLDS.key())
    network.put(ALICE, METADATA_COLLECTION, FRAMES.key(), value)
    return f"at://{ALICE}/{METADATA_COLLECTION}/{FRAMES.key()}"


def _grant_of_another_name(network: FakeNetwork) -> str:
    value = network.value(INDEX_DID, ENTRY_COLLECTION, "counts")
    network.put(INDEX_DID, ENTRY_COLLECTION, "numbers", value)
    return f"at://{INDEX_DID}/{ENTRY_COLLECTION}/numbers"


def _grant_of_nothing(network: FakeNetwork) -> str:
    gone = package_uri(BOB, PackageName(member="gone"))
    network.put(
        INDEX_DID,
        ENTRY_COLLECTION,
        "gone",
        grant_record(Grant(name="gone", subject=gone)),
    )
    return f"at://{INDEX_DID}/{ENTRY_COLLECTION}/gone"


def _grant_of_a_withdrawn_package(network: FakeNetwork) -> str:
    Publisher(network.repository(BOB)).yank(COUNTS, Version.parse("0.1.0"), yanked=True)
    return f"at://{INDEX_DID}/{ENTRY_COLLECTION}/counts"


def _grant_of_an_unreleased_workspace(network: FakeNetwork) -> str:
    network.put(CAROL, WORKSPACE_COLLECTION, "drafts", workspace_value("drafts"))
    grant = Grant(name="drafts", subject=workspace_uri(CAROL, "drafts"))
    network.put(INDEX_DID, WORKSPACE_ENTRY_COLLECTION, "drafts", grant_record(grant))
    return f"at://{INDEX_DID}/{WORKSPACE_ENTRY_COLLECTION}/drafts"


def _one_name_granted_twice(network: FakeNetwork) -> str:
    logics = PackageName(member="logics")
    publish_version(network, BOB, logics, "0.1.0")
    grant = Grant(name="logics", subject=package_uri(BOB, logics))
    network.put(INDEX_DID, ENTRY_COLLECTION, "logics", grant_record(grant))
    return f"at://{INDEX_DID}/{WORKSPACE_ENTRY_COLLECTION}/logics"


def _package_of_no_workspace_record(network: FakeNetwork) -> str:
    network.delete(ALICE, WORKSPACE_COLLECTION, "logics")
    return package_uri(ALICE, WORLDS)


def _package_without_version(network: FakeNetwork) -> str:
    network.delete(BOB, COLLECTION, "counts:0.1.0")
    return package_uri(BOB, COUNTS)


def _unlisted_member(network: FakeNetwork) -> str:
    extra = PackageName(member="models", workspace="logics")
    publish_version(network, ALICE, extra, "0.1.0")
    return package_uri(ALICE, extra)


def _stale_package(network: FakeNetwork) -> str:
    _edit(network, BOB, PACKAGE_COLLECTION, "counts", source="https://example.org/b")
    return f"at://{BOB}/{COLLECTION}/counts:0.1.0"


def _dependency_gone(network: FakeNetwork) -> str:
    gone = requirement(CAROL, PackageName(member="gone"), "0.1.0")
    return publish_version(network, BOB, COUNTS, "0.1.1", [gone]).uri


def _dependency_unsatisfied(network: FakeNetwork) -> str:
    return publish_version(
        network, BOB, COUNTS, "0.1.1", [requirement(ALICE, WORLDS, "0.1.5")]
    ).uri


def _dependency_on_another_line(network: FakeNetwork) -> str:
    publish_version(network, ALICE, WORLDS, "0.3.0")
    return publish_version(
        network, BOB, COUNTS, "0.1.1", [requirement(ALICE, WORLDS, "0.2.0")]
    ).uri


def _workspace_without_release(network: FakeNetwork) -> str:
    network.put(BOB, WORKSPACE_COLLECTION, "drafts", workspace_value("drafts"))
    return workspace_uri(BOB, "drafts")


def _release_of_a_deleted_member(network: FakeNetwork) -> str:
    network.delete(ALICE, COLLECTION, "logics.worlds:0.1.0")
    return f"at://{ALICE}/{WORKSPACE_RELEASE_COLLECTION}/logics:0.1.0"


def _metadata_of_nothing(network: FakeNetwork) -> str:
    gone = PackageName(member="gone")
    network.put(
        BOB,
        METADATA_COLLECTION,
        "gone",
        {"$type": METADATA_COLLECTION, "package": package_uri(BOB, gone)},
    )
    return f"at://{BOB}/{METADATA_COLLECTION}/gone"


def _stale_yank(network: FakeNetwork) -> str:
    _edit(
        network, ALICE, COLLECTION, "logics.worlds:0.1.0", documentation="https://a.b"
    )
    return f"at://{ALICE}/{YANK_COLLECTION}/logics.worlds:0.1.0"


def _claim(network: FakeNetwork) -> str:
    (key,) = network.keys(ALICE, SUCCESSION_COLLECTION)
    return f"at://{ALICE}/{SUCCESSION_COLLECTION}/{key}"


def _unestablished_claim(network: FakeNetwork) -> str:
    (key,) = network.keys(BOB, ENDORSEMENT_COLLECTION)
    network.delete(BOB, ENDORSEMENT_COLLECTION, key)
    return _claim(network)


def _claim_of_a_deleted_source(network: FakeNetwork) -> str:
    network.delete(BOB, COLLECTION, "frames:0.1.0")
    return _claim(network)


def _endorsement_of_nothing(network: FakeNetwork) -> str:
    gone = StrongRef(
        uri=f"at://{ALICE}/{SUCCESSION_COLLECTION}/3kgone",
        cid=network.cid(ALICE, PROFILE_COLLECTION, "self"),
    )
    network.put(BOB, ENDORSEMENT_COLLECTION, "3kstray", endorsement_record(gone))
    return f"at://{BOB}/{ENDORSEMENT_COLLECTION}/3kstray"


def _request_granted(network: FakeNetwork) -> str:
    return _request(network, BOB, INDEX_DID, COUNTS)


def _request_to_itself(network: FakeNetwork) -> str:
    name = PackageName(member="sums")
    publish_version(network, INDEX_DID, name, "0.1.0")
    return _request(network, INDEX_DID, INDEX_DID, name)


def _request_for_a_member(network: FakeNetwork) -> str:
    return _request(network, ALICE, OTHER_INDEX_DID, WORLDS)


def _request_for_nothing(network: FakeNetwork) -> str:
    uri = workspace_uri(BOB, "gone")
    key = request_key(OTHER_INDEX_DID, uri)
    network.put(
        BOB,
        WORKSPACE_REQUEST_COLLECTION,
        key,
        {
            "$type": WORKSPACE_REQUEST_COLLECTION,
            "index": OTHER_INDEX_DID,
            "workspace": {"uri": uri, "cid": "bafygone"},
            "createdAt": CREATED,
        },
    )
    return f"at://{BOB}/{WORKSPACE_REQUEST_COLLECTION}/{key}"


@pytest.mark.parametrize(
    ("violate", "code"),
    [
        (_unknown_collection, "unknown-collection"),
        (_undefined_field, "malformed"),
        (_missing_field, "malformed"),
        (_no_object, "malformed"),
        (_key_disagrees, "malformed"),
        (_malformed_key, "malformed"),
        (_metadata_of_another, "malformed"),
        (_grant_of_another_name, "malformed"),
        (_grant_of_nothing, "dangling"),
        (_grant_of_a_withdrawn_package, "grant"),
        (_grant_of_an_unreleased_workspace, "grant"),
        (_one_name_granted_twice, "grant"),
        (_package_of_no_workspace_record, "dangling"),
        (_package_without_version, "package"),
        (_unlisted_member, "package"),
        (_stale_package, "stale"),
        (_dependency_gone, "dangling"),
        (_dependency_unsatisfied, "dependency"),
        (_dependency_on_another_line, "dependency"),
        (_workspace_without_release, "workspace"),
        (_release_of_a_deleted_member, "dangling"),
        (_metadata_of_nothing, "dangling"),
        (_stale_yank, "stale"),
        (_unestablished_claim, "claim"),
        (_claim_of_a_deleted_source, "claim"),
        (_endorsement_of_nothing, "dangling"),
        (_request_granted, "request"),
        (_request_to_itself, "request"),
        (_request_for_a_member, "malformed"),
        (_request_for_nothing, "dangling"),
    ],
    ids=lambda value: value.__name__.strip("_") if callable(value) else "",
)
def test_each_violation_is_reported(
    coherent: FakeNetwork, violate: Violation, code: str
) -> None:
    uri = violate(coherent)
    found = {(item.uri, item.code) for item in _check() if not item.note}
    assert (uri, code) in found


def test_a_staged_workspace_may_lack_its_release(coherent: FakeNetwork) -> None:
    unlisted = _unlisted_member(coherent)
    _workspace_without_release(coherent)
    assert {item.uri for item in _check("@alice.test/logics")} == {
        workspace_uri(BOB, "drafts")
    }
    assert {item.uri for item in _check("drafts")} == {unlisted}
    assert _check("logics", "drafts") == ()


def test_a_superseded_version_nothing_names_is_noted(coherent: FakeNetwork) -> None:
    """One that a dependency's minimum or a release names is not."""
    publish_version(coherent, BOB, COUNTS, "0.1.1")
    publish_version(coherent, ALICE, WORLDS, "0.1.1")
    (found,) = _check()
    assert found.note and found.code == "superseded"
    assert found.uri == f"at://{BOB}/{COLLECTION}/counts:0.1.0"


def test_building_every_version_reports_the_ones_that_fail(
    coherent: FakeNetwork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[str] = []

    def directory(entry: IndexEntry, cache: GitCache) -> Path:
        built.append(entry.identity().render())
        if entry.name == "worlds":
            raise PackageIndexError("module worlds does not parse")
        return tmp_path

    monkeypatch.setattr(records, "released_directory", directory)
    monkeypatch.setattr(records, "package_version_interface", lambda *_, entry: None)
    (found,) = check_records(ACCOUNTS, index=INDEX, build=GitCache(tmp_path / "git"))
    assert found.code == "build" and "does not parse" in found.message
    assert sorted(built) == ["counts", "frames", "logics/frames", "logics/worlds"]


def test_references_are_found_at_any_depth() -> None:
    uri = package_uri(ALICE, WORLDS)
    value: JsonObject = {
        "a": [{"b": {"uri": uri, "cid": "c"}}, uri],
        "note": f"see {uri}",
        "data": "at://did:plc:alice/org.example.thing/one",
    }
    assert [(item.uri, item.cid) for item in references(value)] == [
        (uri, ""),
        (uri, "c"),
    ]


# -- plans ------------------------------------------------------------------------


def _bare(network: FakeNetwork) -> None:
    """Alice's ``worlds`` and ``frames`` outside any workspace, each twice."""
    worlds, frames = PackageName(member="worlds"), PackageName(member="frames")
    for version in ("0.1.0", "0.2.0"):
        publish_version(network, ALICE, worlds, version)
        publish_version(
            network, ALICE, frames, version, [requirement(ALICE, worlds, version)]
        )
    network.put(
        ALICE,
        METADATA_COLLECTION,
        "worlds",
        {
            "$type": METADATA_COLLECTION,
            "package": package_uri(ALICE, worlds),
            "description": "Possible worlds.",
            "source": "https://example.org/worlds",
        },
    )
    Publisher(network.repository(ALICE)).yank(
        worlds, Version.parse("0.2.0"), yanked=False
    )


RENAMES = (
    PackageRename(old=PackageName(member="worlds"), new=WORLDS, version="0.2.0"),
    PackageRename(old=PackageName(member="frames"), new=FRAMES, version="0.2.0"),
)
SOURCE = "https://example.org/logics"


def _apply(
    network: FakeNetwork, plan: RecordPlan, tmp_path: Path, did: str = ALICE
) -> list[str]:
    lines: list[str] = []
    apply_plan(
        plan,
        network.repository(did),
        backup=tmp_path / "backup.json",
        report=lines.append,
    )
    return lines


def _all_keys(network: FakeNetwork, did: str) -> set[tuple[str, str]]:
    return {(kind, key) for owner, kind, key in network.records if owner == did}


def test_packages_move_into_a_workspace_the_plan_creates(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _bare(network)
    dated = network.value(ALICE, COLLECTION, "frames:0.2.0")["createdAt"]
    before = dict(network.records)
    plan = plan_rename("alice.test", RENAMES, source=SOURCE, readers=(INDEX,))
    assert network.records == before
    assert parse_plan(plan.render(), where="plan.json") == plan
    assert [
        (write.action, write.uri.removeprefix(f"at://{ALICE}/dev.quivers."))
        for write in plan.writes
    ] == [
        ("create", "workspace.workspace/logics"),
        ("create", "package.package/logics.frames"),
        ("create", "package.package/logics.worlds"),
        ("create", "package.version/logics.frames:0.2.0"),
        ("create", "package.version/logics.worlds:0.2.0"),
        ("create", "package.yank/logics.worlds:0.2.0"),
        ("create", "package.metadata/logics.worlds"),
        ("delete", "package.yank/worlds:0.2.0"),
        ("delete", "package.metadata/worlds"),
        ("delete", "package.version/frames:0.1.0"),
        ("delete", "package.version/frames:0.2.0"),
        ("delete", "package.version/worlds:0.1.0"),
        ("delete", "package.version/worlds:0.2.0"),
        ("delete", "package.package/frames"),
        ("delete", "package.package/worlds"),
    ]
    _apply(network, plan, tmp_path)
    assert check_records(["alice.test"], index=INDEX, staged=["logics"]) == ()
    frames = network.value(ALICE, COLLECTION, "logics.frames:0.2.0")
    assert frames["createdAt"] == dated
    assert network.value(ALICE, WORKSPACE_COLLECTION, "logics")["source"] == SOURCE
    metadata = network.value(ALICE, METADATA_COLLECTION, "logics.worlds")
    assert (metadata["source"], metadata["description"]) == (SOURCE, "Possible worlds.")
    entry = Publisher(network.repository(ALICE)).entry(FRAMES, Version.parse("0.2.0"))
    assert entry.dependencies[0].package == package_uri(ALICE, WORLDS)


def test_a_release_is_rewritten_in_place_and_follows_another_account(
    network: FakeNetwork, tmp_path: Path
) -> None:
    """A release that lists bare packages lists the members afterwards."""
    sums, new_sums = (
        PackageName(member="sums"),
        PackageName(member="sums", workspace="math"),
    )
    publish_version(network, BOB, new_sums, "0.1.0")
    release_workspace(network, BOB, "math", "0.1.0", {"sums": "0.1.0"})
    bare = PackageName(member="worlds")
    publish_version(network, ALICE, bare, "0.1.0", [requirement(BOB, sums, "0.1.0")])
    publish_version(network, ALICE, WORLDS, "0.1.0")
    release_workspace(network, ALICE, "logics", "0.1.0", {"worlds": "0.1.0"})
    key = "logics:0.1.0"
    release = network.value(ALICE, WORKSPACE_RELEASE_COLLECTION, key)
    network.put(
        ALICE,
        WORKSPACE_RELEASE_COLLECTION,
        key,
        {
            **release,
            "members": [
                {
                    "package": {
                        "uri": package_uri(ALICE, bare),
                        "cid": network.cid(ALICE, PACKAGE_COLLECTION, "worlds"),
                    },
                    "release": {
                        "uri": f"at://{ALICE}/{COLLECTION}/worlds:0.1.0",
                        "cid": network.cid(ALICE, COLLECTION, "worlds:0.1.0"),
                    },
                    "path": "packages/worlds",
                }
            ],
        },
    )
    network.delete(ALICE, COLLECTION, "logics.worlds:0.1.0")
    network.delete(ALICE, PACKAGE_COLLECTION, "logics.worlds")
    plan = plan_rename(
        ALICE,
        [PackageRename(old=bare, new=WORLDS)],
        follow={package_uri(BOB, sums): package_uri(BOB, new_sums)},
        readers=(INDEX,),
    )
    assert [write.action for write in plan.writes] == [
        "create",
        "create",
        "replace",
        "delete",
        "delete",
    ]
    _apply(network, plan, tmp_path)
    assert check_records(["alice.test", "bob.test"], index=INDEX) == ()


def test_records_that_name_a_renamed_package_are_left_to_their_accounts(
    network: FakeNetwork,
) -> None:
    _bare(network)
    worlds = PackageName(member="worlds")
    dependent = publish_version(
        network, BOB, COUNTS, "0.1.0", [requirement(ALICE, worlds, "0.2.0")]
    ).uri
    grant = Grant(name="worlds", subject=package_uri(ALICE, worlds))
    network.put(INDEX_DID, ENTRY_COLLECTION, "worlds", grant_record(grant))
    plan = plan_rename(ALICE, RENAMES, source=SOURCE, readers=(INDEX, "bob.test"))
    entry = f"at://{INDEX_DID}/{ENTRY_COLLECTION}/worlds"
    assert [item.uri for item in plan.referrers] == [dependent, entry]
    assert f"left: {dependent} names" in "\n".join(plan.lines())
    assert all(f"for {did} to change" in " ".join(plan.lines()) for did in (BOB,))


@pytest.mark.parametrize(
    ("renames", "source", "message"),
    [
        (RENAMES, "", "name its repository"),
        ([PackageRename(old=COUNTS, new=COUNTS)], SOURCE, "counts does not exist"),
        (
            [PackageRename(old=PackageName(member="worlds"), new=FRAMES)],
            SOURCE,
            "which a rename keeps",
        ),
        ([RENAMES[0].with_(version="0.9.0")], SOURCE, "worlds:0.9.0 does not exist"),
        (
            [RENAMES[0].with_(new=PackageName(member="worlds"))],
            SOURCE,
            "exists already",
        ),
    ],
    ids=["no-source", "absent", "own-name", "version", "taken"],
)
def test_renames_that_cannot_be_planned(
    network: FakeNetwork, renames: list[PackageRename], source: str, message: str
) -> None:
    _bare(network)
    with pytest.raises(RecordPlanError, match=message):
        plan_rename(ALICE, renames, source=source, readers=(INDEX,))


def test_deletion_is_refused_while_a_record_names_the_target(
    coherent: FakeNetwork, tmp_path: Path
) -> None:
    release = f"at://{ALICE}/{WORKSPACE_RELEASE_COLLECTION}/logics:0.1.0"
    worlds = f"at://{ALICE}/{COLLECTION}/logics.worlds:0.1.0"
    with pytest.raises(RecordPlanError, match=f"{release} names {worlds}"):
        plan_deletion([worlds], readers=(INDEX,))
    with pytest.raises(RecordPlanError, match="logics.frames:0.2.0 needs"):
        plan_deletion(
            [worlds, release, f"at://{ALICE}/{YANK_COLLECTION}/logics.worlds:0.1.0"],
            readers=(INDEX,),
        )
    with pytest.raises(RecordPlanError, match="no such record"):
        plan_deletion([f"{worlds}1"], readers=(INDEX,))
    with pytest.raises(RecordPlanError, match="a plan concerns one account"):
        plan_deletion([worlds, package_uri(BOB, COUNTS)], readers=(INDEX,))
    with pytest.raises(RecordPlanError, match="is not the AT-URI"):
        plan_deletion(["at://alice.test/other"], readers=(INDEX,))


def test_an_account_is_emptied_with_its_malformed_records(
    coherent: FakeNetwork, tmp_path: Path
) -> None:
    """Records of any shape are deleted, each before the records it names."""
    for violate in (_unknown_collection, _missing_field, _no_object):
        violate(coherent)
    (endorsement,) = coherent.keys(BOB, ENDORSEMENT_COLLECTION)
    coherent.delete(BOB, ENDORSEMENT_COLLECTION, endorsement)
    coherent.delete(INDEX_DID, WORKSPACE_ENTRY_COLLECTION, "logics")
    uris = [f"at://{ALICE}/{kind}/{key}" for kind, key in _all_keys(coherent, ALICE)]
    plan = plan_deletion(uris, readers=(INDEX, "bob.test"))
    order = [write.uri for write in plan.writes]
    release = f"at://{ALICE}/{WORKSPACE_RELEASE_COLLECTION}/logics:0.1.0"
    assert order.index(release) < order.index(package_uri(ALICE, WORLDS))
    assert order.index(package_uri(ALICE, WORLDS)) < order.index(
        workspace_uri(ALICE, "logics")
    )
    kept = dict(coherent.records)
    _apply(coherent, plan, tmp_path)
    assert _all_keys(coherent, ALICE) == set()
    backup = json.loads((tmp_path / "backup.json").read_text())
    assert {row["uri"]: (row["cid"], row["value"]) for row in backup["records"]} == {
        f"at://{did}/{kind}/{key}": stored
        for (did, kind, key), stored in kept.items()
        if did == ALICE
    }


def test_applying_resumes_after_every_interruption(
    network: FakeNetwork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bare(network)
    plan = plan_rename(ALICE, RENAMES, source=SOURCE, readers=(INDEX,))
    start = dict(network.records)
    _apply(network, plan, tmp_path)
    end = dict(network.records)
    for count in range(1, len(plan.writes)):
        network.records.clear()
        network.records.update(start)
        backup = tmp_path / f"backup-{count}.json"
        made: list[str] = []

        def report(line: str, *, made: list[str] = made, count: int = count) -> None:
            made.append(line)
            if len(made) == count + 1:
                raise InterruptedError(line)

        with pytest.raises(InterruptedError):
            apply_plan(plan, network.repository(ALICE), backup=backup, report=report)
        kept = backup.read_text()
        left = apply_plan(
            plan, network.repository(ALICE), backup=backup, report=lambda _line: None
        )
        assert left == len(plan.writes) - count
        assert network.records == end
        assert backup.read_text() == kept
    assert _apply(network, plan, tmp_path) == []


@pytest.mark.parametrize(
    "drift", ["deleted-changed", "created-exists", "pinned-changed"]
)
def test_nothing_is_written_when_a_record_changed(
    network: FakeNetwork, tmp_path: Path, drift: str
) -> None:
    _bare(network)
    if drift == "pinned-changed":
        publish_version(
            network, ALICE, PackageName(member="a", workspace="logics"), "0.1.0"
        )
        release_workspace(network, ALICE, "logics", "0.1.0", {"a": "0.1.0"})
        release = network.value(ALICE, WORKSPACE_RELEASE_COLLECTION, "logics:0.1.0")
        assert isinstance(release["members"], list)
        row: JsonObject = {
            "package": {
                "uri": package_uri(ALICE, PackageName(member="worlds")),
                "cid": network.cid(ALICE, PACKAGE_COLLECTION, "worlds"),
            },
            "release": {
                "uri": f"at://{ALICE}/{COLLECTION}/worlds:0.2.0",
                "cid": network.cid(ALICE, COLLECTION, "worlds:0.2.0"),
            },
            "path": "packages/worlds",
        }
        network.put(
            ALICE,
            WORKSPACE_RELEASE_COLLECTION,
            "logics:0.1.0",
            {**release, "members": [*release["members"], row]},
        )
    plan = plan_rename(ALICE, RENAMES, source=SOURCE, readers=(INDEX,))
    if drift == "deleted-changed":
        _edit(network, ALICE, METADATA_COLLECTION, "worlds", description="Edited.")
    elif drift == "created-exists":
        network.put(ALICE, WORKSPACE_COLLECTION, "logics", workspace_value("logics"))
    else:
        _edit(network, ALICE, WORKSPACE_COLLECTION, "logics", source="https://b.org")
    before = dict(network.records)
    with pytest.raises(RecordPlanError, match="nothing was written"):
        _apply(network, plan, tmp_path)
    assert network.records == before
    assert not (tmp_path / "backup.json").exists()


def test_a_plan_is_applied_to_its_own_account(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _bare(network)
    plan = plan_rename(ALICE, RENAMES, source=SOURCE, readers=(INDEX,))
    with pytest.raises(RecordPlanError, match="the plan is for"):
        _apply(network, plan, tmp_path, did=BOB)
    (tmp_path / "backup.json").write_text('{"records": []}')
    with pytest.raises(RecordPlanError, match="lacks records this plan changes"):
        _apply(network, plan, tmp_path)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[]", "not a JSON object"),
        ('{"account": "did:plc:a", "writes": [], "extra": 1}', "unknown keys: extra"),
        (
            '{"account": "did:plc:a", "writes": [{"action": "drop", "uri": "x"}]}',
            "action must be",
        ),
        (
            '{"account": "did:plc:a", "writes": [{"action": "delete", "cid": "c", '
            '"uri": "at://did:plc:b/dev.quivers.package.package/x"}]}',
            "no Quivers record of did:plc:a",
        ),
        (
            '{"account": "did:plc:a", "writes": [{"action": "delete", '
            '"uri": "at://did:plc:a/dev.quivers.package.package/x"}]}',
            "has its cid",
        ),
        (
            '{"account": "did:plc:a", "writes": [{"action": "create", '
            '"uri": "at://did:plc:a/dev.quivers.package.package/x"}]}',
            "has a value",
        ),
    ],
)
def test_malformed_plans_are_refused(text: str, message: str) -> None:
    with pytest.raises(RecordPlanError, match=message):
        parse_plan(text, where="plan.json")


# -- the command line -------------------------------------------------------------


def _run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["qvr", "records", *arguments])
    return main()


def test_list_prints_every_record_and_what_it_names(
    coherent: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _unknown_collection(coherent)
    coherent.put(ALICE, "org.example.thing", "one", {"text": "unrelated"})
    assert _run(monkeypatch, "list", "alice.test", "--json") == 0
    (account,) = json.loads(capsys.readouterr().out)
    assert account["did"] == ALICE
    listed = {row["uri"]: row["names"] for row in account["records"]}
    assert set(listed) == {
        f"at://{ALICE}/{kind}/{key}"
        for kind, key in _all_keys(coherent, ALICE)
        if kind.startswith("dev.quivers.")
    }
    assert listed[package_uri(ALICE, WORLDS)] == [
        {"uri": workspace_uri(ALICE, "logics")}
    ]
    assert _run(monkeypatch, "list", "@alice.test", "bob.test") == 0
    out = capsys.readouterr().out
    assert f"  {PACKAGE_COLLECTION} (2)\n    logics.frames\n" in out
    assert f"      names {workspace_uri(ALICE, 'logics')}\n" in out
    assert "unrelated" not in out and "org.example" not in out


def test_check_exits_one_on_a_finding_alone(
    coherent: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = ("check", *ACCOUNTS, "--index", INDEX)
    publish_version(coherent, BOB, COUNTS, "0.1.1")
    assert _run(monkeypatch, *arguments) == 0
    out = capsys.readouterr().out
    assert out.startswith("note: ") and out.endswith(": coherent\n")
    _unlisted_member(coherent)
    assert _run(monkeypatch, *arguments) == 1
    assert capsys.readouterr().out.endswith(": 1 finding\n")
    assert _run(monkeypatch, *arguments, "--json") == 1
    assert [item["code"] for item in json.loads(capsys.readouterr().out)] == [
        "package",
        "superseded",
    ]
    assert _run(monkeypatch, *arguments, "--staged", "logics") == 0
    assert _run(monkeypatch, "check", "nobody.test", "--index", INDEX) == 1


def test_rename_and_delete_plan_and_apply_writes(
    network: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _bare(network)
    start = dict(network.records)
    plan = tmp_path / "plan.json"
    rename = (
        "rename",
        "@alice.test/worlds@0.2.0",
        "@alice.test/logics/worlds",
        "@alice.test/frames@0.2.0",
        "@alice.test/logics/frames",
        "--source",
        SOURCE,
        "--index",
        INDEX,
    )
    assert _run(monkeypatch, *rename) == 2
    assert "--plan FILE" in capsys.readouterr().err
    assert _run(monkeypatch, *rename, "--dry-run", "--plan", str(plan)) == 0
    printed = capsys.readouterr().out
    assert not plan.exists()
    assert _run(monkeypatch, *rename, "--plan", str(plan)) == 0
    assert capsys.readouterr().out.startswith(printed)
    assert _run(monkeypatch, "apply", str(plan), "--dry-run") == 0
    assert capsys.readouterr().out.startswith(printed)
    assert network.records == start
    assert _run(monkeypatch, "apply", str(plan)) == 0
    out = capsys.readouterr().out
    assert printed in out and out.endswith("made 15 writes of 15\n")
    assert (tmp_path / "plan.backup.json").is_file()
    assert _run(monkeypatch, "apply", str(plan)) == 0
    assert capsys.readouterr().out == "made 0 writes of 15\n"

    metadata = f"at://{ALICE}/{METADATA_COLLECTION}/logics.worlds"
    package = package_uri(ALICE, WORLDS)
    second = tmp_path / "delete.json"
    arguments = ("--index", INDEX, "--plan", str(second))
    assert _run(monkeypatch, "delete", package, *arguments) == 1
    assert f"{metadata} names {package}" in capsys.readouterr().err
    assert _run(monkeypatch, "delete", metadata, *arguments) == 0
    assert _run(monkeypatch, "apply", str(second)) == 0
    assert rkey_of(metadata) not in network.keys(ALICE, METADATA_COLLECTION)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("@alice.test/worlds",), "in pairs"),
        (("worlds", "@alice.test/logics/worlds"), "names no publisher"),
        (("@alice.test/worlds", "@bob.test/worlds"), "stays in one account"),
    ],
)
def test_malformed_renames(
    network: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: tuple[str, ...],
    message: str,
) -> None:
    assert _run(monkeypatch, "rename", *arguments, "--dry-run") == 2
    assert message in capsys.readouterr().err


def test_an_account_reads_only_quivers_collections(coherent: FakeNetwork) -> None:
    coherent.put(BOB, "org.example.thing", "one", {"text": "unrelated"})
    account = read_account("bob.test", ProvenanceView())
    assert account.did == BOB
    assert {held.collection for held in account.records} <= set(COLLECTIONS)
