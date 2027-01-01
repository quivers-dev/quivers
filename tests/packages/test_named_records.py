"""Package, workspace, and grant records carry the workspace of every package."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

from quivers.packages.atindex import (  # noqa: E402
    AtprotoIndex,
    Grant,
    PublishedPackage,
    Publisher,
    entry_record,
    grant_record,
    package_record,
    parse_grant,
    parse_package_record,
    parse_record,
    record_key,
)
from quivers.packages.atnames import (  # noqa: E402
    COLLECTION,
    ENTRY_COLLECTION,
    PACKAGE_COLLECTION,
    WORKSPACE_COLLECTION,
    WORKSPACE_ENTRY_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    PackageName,
    package_uri,
)
from quivers.packages.atrepo import (  # noqa: E402
    JsonObject,
    JsonValue,
    StoredRecord,
)
from quivers.packages.atworkspace import (  # noqa: E402
    WorkspacePublisher,
    official_listing,
    parse_workspace_record,
    parse_workspace_release,
    workspace_record,
    workspace_uri,
)
from quivers.packages.git import GitCache  # noqa: E402
from quivers.packages.index import (  # noqa: E402
    IndexEntry,
    IndexRequirement,
    PackageIndex,
    PackageIndexError,
    entry_path,
    parse_entry,
    render_entry,
)
from quivers.packages.versions import Version  # noqa: E402

from tests.packages._lexicons import assert_valid, content_cid  # noqa: E402
from tests.packages._network import (  # noqa: E402
    ALICE,
    BOB,
    INDEX,
    INDEX_DID,
    FakeNetwork,
    fake_network,
)
from tests.packages._support import commit_all  # noqa: E402

WORLDS = PackageName(member="worlds", workspace="logics")
FRAMES = PackageName(member="frames", workspace="logics")
COUNTS = PackageName(member="counts")
LOGICS_URI = workspace_uri(ALICE, "logics")
GIT = "https://example.org/logics.git"
ONE = Version.parse("1.0.0")
TWO = Version.parse("2.0.0")


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


def _entry(name: PackageName, version: Version = ONE) -> IndexEntry:
    return IndexEntry(
        name=name.member,
        workspace=name.workspace,
        version=version,
        url=GIT,
        commit="0" * 40,
    )


def _stored(rkey: str, value: JsonObject) -> StoredRecord:
    return StoredRecord(rkey=rkey, cid=content_cid(value), value=value)


def _published(name: PackageName) -> PublishedPackage:
    return PublishedPackage(
        name=name,
        uri=package_uri(ALICE, name),
        cid=content_cid({"package": name.key()}),
        source=GIT,
    )


# -- package records ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "workspace"), [(WORLDS, LOGICS_URI), (COUNTS, "")], ids=["member", "alone"]
)
def test_a_package_record_names_its_workspace_when_its_key_does(
    name: PackageName, workspace: str
) -> None:
    value = package_record(name, GIT, workspace=workspace)
    assert_valid(PACKAGE_COLLECTION, value)
    assert value["name"] == name.member
    assert value.get("workspace", "") == workspace
    found = parse_package_record(_stored(name.key(), value), did=ALICE)
    assert (found.name, found.uri) == (name, package_uri(ALICE, name))


def test_a_package_record_and_its_workspace_agree() -> None:
    with pytest.raises(PackageIndexError, match="names no workspace record"):
        package_record(WORLDS, GIT)
    with pytest.raises(PackageIndexError, match="its key names no workspace"):
        package_record(COUNTS, GIT, workspace=LOGICS_URI)
    other = workspace_uri(ALICE, "grammars")
    with pytest.raises(PackageIndexError, match="key names the workspace logics"):
        package_record(WORLDS, GIT, workspace=other)
    value = package_record(WORLDS, GIT, workspace=LOGICS_URI)
    bare: JsonObject = {key: item for key, item in value.items() if key != "workspace"}
    refusals: list[tuple[str, JsonObject, str]] = [
        ("logics.worlds", bare, "names no workspace record"),
        ("worlds", value, "its key names no workspace"),
        ("grammars.worlds", value, "key names the workspace grammars"),
        ("logics.frames", value, "names the package worlds"),
        ("logics/worlds", value, "not a package's record key"),
        ("a.logics.worlds", value, "not a package's record key"),
        (
            "logics.worlds",
            {**value, "workspace": workspace_uri(BOB, "logics")},
            "of another repository",
        ),
        (
            "logics.worlds",
            {**value, "workspace": package_uri(ALICE, COUNTS)},
            "not a workspace's AT-URI",
        ),
    ]
    for rkey, record, refusal in refusals:
        with pytest.raises(PackageIndexError, match=refusal):
            parse_package_record(_stored(rkey, record), did=ALICE)


# -- version records ---------------------------------------------------------------


def _dependent() -> IndexEntry:
    return _entry(WORLDS).with_(
        dependencies=(
            IndexRequirement(
                name="counts", minimum=ONE, package=package_uri(BOB, COUNTS)
            ),
            IndexRequirement(
                name="frames",
                minimum=ONE,
                package=package_uri(ALICE, FRAMES),
                workspace="logics",
            ),
        )
    )


def test_a_version_record_reads_every_workspace_from_its_uris() -> None:
    entry = _dependent()
    value = entry_record(entry, package=_published(WORLDS))
    assert_valid(COLLECTION, value)
    assert value["name"] == "worlds" and "workspace" not in value
    uri = package_uri(ALICE, WORLDS)
    found = parse_record(value, where="t", package=uri)
    assert found == entry
    assert found.identity() == WORLDS
    assert [item.identity() for item in found.dependencies] == [COUNTS, FRAMES]
    assert record_key(WORLDS, ONE) == "logics.worlds:1.0.0"
    assert record_key(COUNTS, ONE) == "counts:1.0.0"


def test_a_version_record_of_another_package_is_refused() -> None:
    entry = _dependent()
    alone = PackageName(member="worlds")
    for other in (alone, PackageName(member="worlds", workspace="grammars"), FRAMES):
        with pytest.raises(PackageIndexError, match="is not a version of"):
            entry_record(entry, package=_published(other))
    value = entry_record(entry, package=_published(WORLDS))
    with pytest.raises(PackageIndexError, match="belongs to .*logics.worlds, not to"):
        parse_record(value, where="t", package=package_uri(ALICE, alone))
    with pytest.raises(PackageIndexError, match="names the package frames"):
        parse_record(
            {**value, "name": "frames"}, where="t", package=package_uri(ALICE, WORLDS)
        )


def test_a_dependencys_workspace_agrees_with_its_uri() -> None:
    frames = _dependent().dependencies[1]
    for workspace in ("", "grammars"):
        entry = _entry(WORLDS).with_(dependencies=(frames.with_(workspace=workspace),))
        with pytest.raises(PackageIndexError, match="but names the package"):
            entry_record(entry, package=_published(WORLDS))


# -- publishing --------------------------------------------------------------------


def test_publishing_a_member_writes_its_workspace_then_its_package(
    network: FakeNetwork,
) -> None:
    publisher = Publisher(network.repository(ALICE))
    published = publisher.publish(_entry(WORLDS))
    assert published.uri == f"at://{ALICE}/{COLLECTION}/logics.worlds:1.0.0"
    assert list(network.records) == [
        (ALICE, WORKSPACE_COLLECTION, "logics"),
        (ALICE, PACKAGE_COLLECTION, "logics.worlds"),
        (ALICE, COLLECTION, "logics.worlds:1.0.0"),
    ]
    package = network.value(ALICE, PACKAGE_COLLECTION, "logics.worlds")
    assert package["workspace"] == LOGICS_URI
    workspace = network.cid(ALICE, WORKSPACE_COLLECTION, "logics")
    publisher.publish(_entry(FRAMES))
    assert network.cid(ALICE, WORKSPACE_COLLECTION, "logics") == workspace
    publisher.publish(_entry(COUNTS))
    assert network.keys(ALICE, WORKSPACE_COLLECTION) == ("logics",)
    assert "workspace" not in network.value(ALICE, PACKAGE_COLLECTION, "counts")
    with pytest.raises(PackageIndexError, match="a published version never changes"):
        publisher.publish(_entry(WORLDS))


def test_packages_of_one_member_name_are_told_apart_by_workspace(
    network: FakeNetwork,
) -> None:
    publisher = Publisher(network.repository(ALICE))
    alone = PackageName(member="worlds")
    other = PackageName(member="worlds", workspace="grammars")
    publisher.publish(_entry(WORLDS))
    publisher.publish(_entry(alone, TWO))
    assert publisher.versions(WORLDS) == (ONE,)
    assert publisher.versions(alone) == (TWO,)
    assert publisher.versions(other) == () and publisher.package(other) is None
    publisher.yank(WORLDS, ONE, yanked=True)
    assert publisher.available(WORLDS) == ()
    assert publisher.available(alone) == (TWO,)
    with pytest.raises(PackageIndexError, match="worlds:1.0.0 does not exist"):
        publisher.version(alone, ONE)


# -- grants ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("grant", "collection"),
    [
        (Grant(name="counts", subject=package_uri(ALICE, COUNTS)), ENTRY_COLLECTION),
        (
            Grant(name="logics", subject=LOGICS_URI, status="deprecated"),
            WORKSPACE_ENTRY_COLLECTION,
        ),
    ],
    ids=["package", "workspace"],
)
def test_a_grant_is_of_the_collection_its_subject_needs(
    grant: Grant, collection: str
) -> None:
    value = grant_record(grant)
    assert value["$type"] == collection
    assert_valid(collection, value)
    kind = grant.kind()
    assert parse_grant(value, where="t", kind=kind) == grant
    with pytest.raises(PackageIndexError, match="record, not a"):
        parse_grant(
            value, where="t", kind="package" if kind == "workspace" else "workspace"
        )


@pytest.mark.parametrize(
    ("name", "subject", "refusal"),
    [
        ("worlds", package_uri(ALICE, WORLDS), "belongs to the workspace logics"),
        ("logics.worlds", package_uri(ALICE, WORLDS), "belongs to the workspace"),
        ("planets", package_uri(ALICE, COUNTS), "grants a package its own name"),
        ("planets", LOGICS_URI, "grants a workspace its own name"),
        ("counts", f"at://{ALICE}/{COLLECTION}/counts", "not a workspace's AT-URI"),
    ],
)
def test_a_grant_to_what_does_not_bear_the_name_is_refused(
    name: str, subject: str, refusal: str
) -> None:
    with pytest.raises(PackageIndexError, match=refusal):
        grant_record(Grant(name=name, subject=subject))
    value: JsonObject = {
        "name": name,
        "package": subject,
        "workspace": subject,
        "status": "active",
    }
    kind = "workspace" if subject == LOGICS_URI else "package"
    with pytest.raises(PackageIndexError, match=refusal):
        parse_grant(value, where="t", kind=kind)


def test_a_grant_record_holds_the_kind_its_collection_grants() -> None:
    value: JsonObject = {"name": "logics", "package": LOGICS_URI, "status": "active"}
    with pytest.raises(PackageIndexError, match="is not a package's AT-URI"):
        parse_grant(value, where="t", kind="package")
    with pytest.raises(PackageIndexError, match="workspace must be a string"):
        parse_grant(value, where="t", kind="workspace")


def test_an_index_grants_one_name_to_one_record(network: FakeNetwork) -> None:
    index = AtprotoIndex("main", INDEX, network.repository(INDEX_DID))
    counts = Grant(name="counts", subject=package_uri(ALICE, COUNTS))
    logics = Grant(name="logics", subject=LOGICS_URI)
    assert index.put(counts) == f"at://{INDEX_DID}/{ENTRY_COLLECTION}/counts"
    assert index.put(logics) == f"at://{INDEX_DID}/{WORKSPACE_ENTRY_COLLECTION}/logics"
    assert index.grant("counts") == counts
    assert index.workspace_grant("logics") == logics
    assert index.grants() == (counts, logics)
    with pytest.raises(PackageIndexError, match="logics/<member>.*--workspace logics"):
        index.grant("logics")
    with pytest.raises(PackageIndexError, match="to a package of no workspace"):
        index.workspace_grant("counts")
    with pytest.raises(PackageIndexError, match="grants no planets"):
        index.grant("planets")
    with pytest.raises(PackageIndexError, match="grants no workspace planets"):
        index.workspace_grant("planets")
    for taken in (
        Grant(name="counts", subject=workspace_uri(ALICE, "counts")),
        Grant(name="logics", subject=package_uri(ALICE, PackageName(member="logics"))),
    ):
        with pytest.raises(PackageIndexError, match="not to both"):
            index.put(taken)
    assert index.grants() == (counts, logics)
    moved = logics.with_(subject=workspace_uri(BOB, "logics"), status="transferred")
    index.put(moved)
    assert index.workspace_grant("logics") == moved


def test_a_grant_under_another_key_is_refused(network: FakeNetwork) -> None:
    network.put(
        INDEX_DID,
        WORKSPACE_ENTRY_COLLECTION,
        "grammars",
        grant_record(Grant(name="logics", subject=LOGICS_URI)),
    )
    index = AtprotoIndex("main", INDEX, network.repository(INDEX_DID))
    with pytest.raises(PackageIndexError, match="grants logics, not grammars"):
        index.workspace_grant("grammars")
    with pytest.raises(PackageIndexError, match="grants logics, not grammars"):
        index.grants()


# -- workspaces --------------------------------------------------------------------


def _pin(name: PackageName, version: Version = ONE, did: str = ALICE) -> JsonObject:
    release = f"at://{did}/{COLLECTION}/{record_key(name, version)}"
    return {
        "package": {
            "uri": package_uri(did, name),
            "cid": content_cid({"package": name.key()}),
        },
        "release": {"uri": release, "cid": content_cid({"release": release})},
        "path": f"packages/{name.member}",
    }


def _workspace_release(version: Version, *members: JsonValue) -> JsonObject:
    return {
        "$type": WORKSPACE_RELEASE_COLLECTION,
        "workspace": {"uri": LOGICS_URI, "cid": content_cid({"workspace": "logics"})},
        "name": "logics",
        "version": version.render(),
        "git": GIT,
        "commit": "0" * 40,
        "members": [*members],
        "createdAt": "2026-12-09T14:00:00Z",
    }


def test_a_workspace_record_is_keyed_by_its_name() -> None:
    value = workspace_record("logics", GIT)
    assert_valid(WORKSPACE_COLLECTION, value)
    found = parse_workspace_record(_stored("logics", value), did=ALICE)
    assert (found.name, found.uri, found.source) == ("logics", LOGICS_URI, GIT)
    with pytest.raises(PackageIndexError, match="keyed by its name"):
        parse_workspace_record(_stored("grammars", value), did=ALICE)
    with pytest.raises(PackageIndexError, match="keyed by its name"):
        parse_workspace_record(_stored("a.b", {**value, "name": "a.b"}), did=ALICE)
    with pytest.raises(PackageIndexError, match="record, not a"):
        parse_workspace_record(
            _stored("logics", {**value, "$type": PACKAGE_COLLECTION}), did=ALICE
        )


def test_a_workspace_release_lists_its_own_members() -> None:
    value = _workspace_release(ONE, _pin(WORLDS), _pin(FRAMES))
    assert_valid(WORKSPACE_RELEASE_COLLECTION, value)
    release = parse_workspace_release(_stored("logics:1.0.0", value), did=ALICE)
    assert [member.name for member in release.members] == ["frames", "worlds"]
    member = release.member("worlds")
    assert member is not None and member.package == package_uri(ALICE, WORLDS)
    other = PackageName(member="worlds", workspace="grammars")
    crossed: JsonObject = {**_pin(WORLDS), "package": _pin(other)["package"]}
    versionless: JsonObject = {
        **_pin(WORLDS),
        "release": {"uri": f"at://{ALICE}/{COLLECTION}/logics.worlds", "cid": "b"},
    }
    for pin, refusal in (
        (_pin(COUNTS), "does not belong to the workspace logics"),
        (_pin(other), "does not belong to the workspace logics"),
        (_pin(WORLDS, did=BOB), "not a package version record of this repository"),
        (crossed, "is not a version of"),
        (versionless, "not a version's record key"),
    ):
        with pytest.raises(PackageIndexError, match=refusal):
            parse_workspace_release(
                _stored("logics:1.0.0", _workspace_release(ONE, pin)), did=ALICE
            )
    twice = _workspace_release(ONE, _pin(WORLDS), _pin(WORLDS, TWO))
    with pytest.raises(PackageIndexError, match="pins worlds twice"):
        parse_workspace_release(_stored("logics:1.0.0", twice), did=ALICE)


def test_a_member_is_official_through_the_newest_release_that_lists_it(
    network: FakeNetwork,
) -> None:
    publisher = WorkspacePublisher(network.repository(ALICE))
    with pytest.raises(PackageIndexError, match="has no release"):
        official_listing(publisher, "logics", "worlds")
    for version, members in (
        ("1.0.0", (_pin(WORLDS), _pin(FRAMES))),
        ("2.0.0", (_pin(WORLDS), _pin(FRAMES))),
        ("10.0.0", (_pin(WORLDS),)),
    ):
        network.put(
            ALICE,
            WORKSPACE_RELEASE_COLLECTION,
            f"logics:{version}",
            _workspace_release(Version.parse(version), *members),
        )
    publisher = WorkspacePublisher(network.repository(ALICE))

    def listed(member: str) -> list[str]:
        return [item.version.render() for item in publisher.listings("logics", member)]

    assert listed("worlds") == ["10.0.0", "2.0.0", "1.0.0"]
    assert listed("frames") == ["2.0.0", "1.0.0"]
    assert official_listing(publisher, "logics", "frames").version == TWO
    with pytest.raises(
        PackageIndexError, match=r"lists planets; .* 10\.0\.0, lists logics/worlds$"
    ):
        official_listing(publisher, "logics", "planets")


# -- repositories ------------------------------------------------------------------


def test_a_repository_lists_its_collections_and_deletes_at_a_cid(
    network: FakeNetwork,
) -> None:
    repository = network.repository(ALICE)
    assert repository.collections() == ()
    Publisher(repository).publish(_entry(COUNTS))
    assert repository.collections() == (PACKAGE_COLLECTION, COLLECTION)
    with pytest.raises(PackageIndexError, match="the record changed"):
        repository.delete_record(
            PACKAGE_COLLECTION, "counts", swap_record=content_cid("another")
        )
    assert network.keys(ALICE, PACKAGE_COLLECTION) == ("counts",)
    repository.delete_record(
        PACKAGE_COLLECTION,
        "counts",
        swap_record=network.cid(ALICE, PACKAGE_COLLECTION, "counts"),
    )
    repository.delete_record(COLLECTION, "counts:1.0.0")
    repository.delete_record(COLLECTION, "counts:1.0.0")
    assert repository.collections() == ()


# -- git indexes -------------------------------------------------------------------


def test_a_git_index_files_an_entry_under_its_qualified_name() -> None:
    assert entry_path(WORLDS, ONE) == "logics/worlds/1.0.0.toml"
    assert entry_path(COUNTS, ONE) == "counts/1.0.0.toml"
    entry = _entry(WORLDS).with_(
        dependencies=(
            IndexRequirement(name="counts", minimum=ONE),
            IndexRequirement(name="frames", minimum=ONE, workspace="logics"),
        )
    )
    text = render_entry(entry)
    assert 'workspace = "logics"\n' in text
    assert 'counts = "1.0.0"\n' in text
    assert 'frames = { version = "1.0.0", package = "logics/frames" }\n' in text
    assert parse_entry(text, where="t") == entry
    for old, new, refusal in (
        ('workspace = "logics"', 'workspace = ""', "'' is not a workspace name"),
        ('workspace = "logics"', 'workspace = "a/b"', "is not a workspace name"),
        ('name = "worlds"', 'name = "logics/worlds"', "is not a package name"),
        ('"logics/frames"', '"logics/worlds"', "by its own name"),
        ('"logics/frames"', '"@alice.test/logics/frames"', "not a package name"),
        ('"logics/frames" }', '"logics/frames", index = "main" }', "a table of"),
        (', package = "logics/frames"', "", "a table of a version and a package"),
        ('counts = "1.0.0"', "counts = 1", "must be a version"),
        ('counts = "1.0.0"', 'counts = "one"', "dependencies.counts"),
    ):
        assert text.count(old) == 1, old
        with pytest.raises(PackageIndexError, match=refusal):
            parse_entry(text.replace(old, new), where="t")


def test_a_git_index_lists_members_apart_from_packages_of_no_workspace(
    network: FakeNetwork, tmp_path: Path
) -> None:
    alone = PackageName(member="logics")
    checkout = tmp_path / "index"
    for entry in (_entry(WORLDS), _entry(WORLDS, TWO), _entry(alone, TWO)):
        path = checkout / entry_path(entry.identity(), entry.version)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_entry(entry), encoding="utf-8")
    misfiled = checkout / entry_path(FRAMES, ONE)
    misfiled.parent.mkdir()
    misfiled.write_text(
        render_entry(_entry(PackageName(member="frames"))), encoding="utf-8"
    )
    for stray in ("README.md", "logics/README.md", "a/b/c/1.0.0.toml", "x/notes.toml"):
        path = checkout / stray
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    commit_all(checkout, "entries")
    index = PackageIndex.open(
        "main", checkout.resolve().as_uri(), GitCache(tmp_path / "cache")
    )
    assert index.packages() == (alone, FRAMES, WORLDS)
    assert index.versions(WORLDS) == (ONE, TWO)
    assert index.versions(alone) == (TWO,)
    assert index.versions(PackageName(member="worlds")) == ()
    assert index.entry(WORLDS, TWO).identity() == WORLDS
    with pytest.raises(PackageIndexError, match="describes frames .* not logics/frame"):
        index.entry(FRAMES, ONE)
