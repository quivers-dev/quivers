"""Release provenance from committed declarations and public records."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from quivers.packages import (
    atindex,
    atlineage,
    atprovenance,
    atworkspace,
    ci,
    ci_provenance,
)
from quivers.packages.atlineage import (
    ProvenanceView,
    attest,
    endorse,
    record_uri,
    revoke,
)
from quivers.packages.atnames import (
    ATTESTATION_COLLECTION,
    PACKAGE_COLLECTION,
    SUCCESSION_COLLECTION,
    COLLECTION,
    DERIVATION_COLLECTION,
    WORKSPACE_COLLECTION,
    WORKSPACE_DERIVATION_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    PackageName,
    package_uri,
)
from quivers.packages.atrepo import JsonObject, JsonValue, StoredRecord
from quivers.packages.git import GitCache
from quivers.packages.index import IndexEntry
from quivers.packages.interface import InterfaceSymbol, PackageInterface
from quivers.packages.lineage import rkey_of
from quivers.packages.provenance import module_of
from quivers.packages.release import VersionInterface
from quivers.packages.versions import Version
from tests.packages._records import CREATED, workspace_value
from tests.packages._support import commit_all, git, isolate_git
from tests.packages.test_ci import (
    DID,
    GRAMMARS,
    INDEX,
    OTHER,
    MemoryRepository,
    Release,
    _entry,
    _event,
    _workspace,
)

STAMP = "2026-12-17T00:00:00Z"
VERSION = Version.parse("0.1.0")
PATHS = ("provenance/split.json", "provenance/factor.json", "provenance/move.json")


def _symbol(
    package: str, local: str, body: str, *, type_text: str = "Real"
) -> InterfaceSymbol:
    path = f"{package}.{local}"
    return InterfaceSymbol(
        path=path,
        kind="computation",
        module=module_of(path, "computation"),
        identity=body,
        body=body,
        type=type_text,
    )


SYMBOLS = {
    "old": (
        _symbol("old", "one", "1"),
        _symbol("old", "two", "2"),
        _symbol("old", "gone", "3"),
    ),
    "grammar": (_symbol("grammar", "one", "1"),),
    "categorial": (_symbol("categorial", "second", "2"),),
    "ccg": (),
}


def _pair(source: str, release: int, target: str, relation: str) -> JsonObject:
    return {
        "source": {"release": 0, "path": f"old.{source}"},
        "target": {"release": release, "path": target},
        "relation": relation,
    }


def _split(did: str = OTHER, *, evidence: str = "index") -> JsonObject:
    return {
        "name": "split",
        "release": "0.1.0",
        "kind": "package",
        "sources": [f"@{did}/before/old@0.1.0"],
        "targets": ["grammars/grammar@0.1.0", "grammars/categorial@0.1.0"],
        "pairs": [
            _pair("one", 0, "grammar.one", "same"),
            _pair("two", 1, "categorial.second", "renamed"),
        ],
        "dropped": [
            {
                "symbol": {"release": 0, "path": "old.gone"},
                "reason": "Removed",
                "supersededBy": [{"release": 0, "path": "grammar.one"}],
            }
        ],
        "complete": [0],
        "evidence": evidence,
    }


def _factor() -> JsonObject:
    return {
        "name": "factor",
        "release": "0.1.0",
        "kind": "factored",
        "sources": [f"@{OTHER}/before@0.1.0"],
        "witnesses": ["split"],
        "new": ["grammars/ccg@0.1.0"],
        "evidence": "index",
    }


def _write(root: Path, relative: str, value: JsonObject) -> None:
    file = root / relative
    file.parent.mkdir(exist_ok=True)
    file.write_text(json.dumps(value), encoding="utf-8")


def _workspace_record(
    repo: MemoryRepository,
    workspace: str,
    members: tuple[atindex.PublishedVersion, ...],
    *,
    create: bool = True,
    version: Version = VERSION,
) -> JsonObject:
    identity_uri = record_uri(repo.did, WORKSPACE_COLLECTION, workspace)
    identity = repo.get_record(WORKSPACE_COLLECTION, workspace)
    if identity is None and create:
        identity = repo.create_record(
            WORKSPACE_COLLECTION, workspace, workspace_value(workspace)
        )
    pins: list[JsonValue] = []
    publisher = atindex.Publisher(repo)
    for member in members:
        package = publisher.package(member.entry.identity())
        assert package is not None
        pins.append(
            {
                "package": {"uri": package.uri, "cid": package.cid},
                "release": {"uri": member.uri, "cid": member.cid},
                "path": member.entry.name,
            }
        )
    release: JsonObject = {
        "$type": WORKSPACE_RELEASE_COLLECTION,
        "name": workspace,
        "version": version.render(),
        "git": "https://example.org",
        "commit": "b" * 40,
        "members": pins,
        "createdAt": CREATED,
    }
    key = f"{workspace}:{version.render()}"
    if create and repo.get_record(WORKSPACE_RELEASE_COLLECTION, key) is None:
        assert identity is not None
        release["workspace"] = {"uri": identity_uri, "cid": identity.cid}
        repo.create_record(WORKSPACE_RELEASE_COLLECTION, key, release)
    return {
        "status": "published",
        "uri": record_uri(repo.did, WORKSPACE_RELEASE_COLLECTION, key),
    }


class Scenario:
    """A release with controllable public provenance and package interfaces."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        claims: tuple[JsonObject, ...],
        *,
        index: str = DID,
        version: str = "0.1.0",
    ) -> None:
        isolate_git(monkeypatch, tmp_path)
        self.root = tmp_path / "repository"
        self.root.mkdir()
        (self.root / ".gitignore").write_text(".qvr/\n", encoding="utf-8")
        files = PATHS[: len(claims)]
        extra = "\n[provenance]\nclaims = " + json.dumps(files) + "\n" if files else ""
        _workspace(self.root, GRAMMARS, extra=extra, version=version)
        config = self.root / ci.CONFIG_PATH
        config.write_text(
            config.read_text().replace(f'index = "{INDEX}"', f'index = "{index}"'),
            encoding="utf-8",
        )
        for file, claim in zip(files, claims, strict=True):
            _write(self.root, file, claim)
        commit = commit_all(self.root, f"release {version}", tag=f"v{version}")
        git(self.root, "update-ref", "refs/remotes/origin/main", commit)
        self.release = Release(self.root, commit, tmp_path, monkeypatch)
        self.other = MemoryRepository(OTHER)
        self.index = MemoryRepository(INDEX)
        self.symbols = SYMBOLS.copy()
        self.own = self.release.repository
        self.next_tid = 0
        self.writes: list[tuple[str, str]] = []
        self.interrupt: int | None = None
        monkeypatch.setattr(atindex, "connect_repository", self.connect)
        monkeypatch.setattr(ci, "publish_workspace", self.workspace)
        monkeypatch.setattr(ci_provenance, "release_interface", self.release_interface)
        monkeypatch.setattr(
            ci_provenance, "package_version_interface", self.local_interface
        )
        monkeypatch.setattr(ci_provenance, "new_tid", self.tid)
        monkeypatch.setattr(atlineage, "new_tid", self.tid)
        monkeypatch.setattr(atlineage, "_now", lambda created: STAMP)
        monkeypatch.setattr(atprovenance, "_timestamp", lambda created: STAMP)
        monkeypatch.setattr(atindex, "record_time", lambda created=None: STAMP)
        monkeypatch.setattr(atworkspace, "record_time", lambda created=None: STAMP)
        monkeypatch.setattr(self.own, "create_record", self.write)

    def connect(self, url: str | None = None) -> MemoryRepository:
        assert url is not None
        did = url.removeprefix("at://")
        return {DID: self.own, OTHER: self.other, self.index.did: self.index}[did]

    def tid(self) -> str:
        self.next_tid += 1
        alphabet = "234567abcdefghijklmnopqrstuvwxyz"
        return (
            f"3n4tbz7jlll{alphabet[self.next_tid // 32]}{alphabet[self.next_tid % 32]}"
        )

    def write(
        self,
        collection: str,
        key: str,
        value: Mapping[str, JsonValue],
    ) -> StoredRecord:
        stored = MemoryRepository.create_record(self.own, collection, key, value)
        self.writes.append((collection, key))
        if len(self.writes) == self.interrupt:
            raise InterruptedError(f"interrupted after {collection}/{key}")
        return stored

    def publish_source(
        self,
        name: str = "old",
        did: str = OTHER,
        version: str = "0.1.0",
        workspace: str = "before",
    ) -> atindex.PublishedVersion:
        return atindex.Publisher(self.connect(f"at://{did}")).publish(
            IndexEntry(
                name=name,
                workspace=workspace,
                version=Version.parse(version),
                url="https://example.org/source.git",
                commit="a" * 40,
            )
        )

    def workspace(
        self,
        repository: MemoryRepository,
        version: Version,
        url: str,
        revision: str,
        cache: GitCache,
        *,
        documentation: str | None,
        display_name: str | None,
        description: str | None,
        dry_run: bool = False,
        check: bool = False,
        exact_members: bool = False,
    ) -> JsonObject:
        name = self.release.config.workspace
        publisher = atindex.Publisher(repository)
        records = tuple(
            publisher.version(member.identity(), Version.parse(member.version))
            for member in self.release.members
        )
        if check:
            assert repository.get_record(
                WORKSPACE_RELEASE_COLLECTION, f"{name}:{version.render()}"
            )
        return _workspace_record(
            repository, name, records, create=not (dry_run or check), version=version
        )

    def release_interface(
        self,
        release: atindex.PublishedVersion,
        cache: GitCache,
    ) -> tuple[InterfaceSymbol, ...]:
        return self.symbols[release.entry.name]

    def local_interface(
        self, directory: Path, cache: GitCache, *, entry: IndexEntry | None = None
    ) -> VersionInterface:
        return VersionInterface(
            interface=PackageInterface(
                package=directory.name,
                version=VERSION,
                symbols=self.symbols[directory.name],
            )
        )

    def plan(self) -> ci.Plan:
        return ci.plan(
            self.root,
            self.release.config,
            self.release.plan_path,
            environ=self.release.environ,
            api=self.release.api,
        )

    def publish(self) -> None:
        digest = hashlib.sha256(self.release.plan_path.read_bytes()).hexdigest()
        ci.publish(
            self.root,
            self.release.config,
            self.release.plan_path,
            environ={**self.release.environ, "QVR_PUBLICATION_PLAN_SHA256": digest},
            api=self.release.api,
        )

    def verify(self) -> None:
        ci.verify(
            self.root,
            self.release.config,
            environ={
                key: value
                for key, value in self.release.environ.items()
                if not key.startswith("QVR_ATPROTO")
            },
        )

    def claim(self, collection: str = DERIVATION_COLLECTION) -> str:
        (record,) = self.own.list_records(collection)
        return record_uri(DID, collection, record.rkey)


def _factored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Scenario:
    setup = Scenario(tmp_path, monkeypatch, (_split(), _factor()))
    source = setup.publish_source()
    _workspace_record(setup.other, "before", (source,))
    return setup


def test_factored_release_checks_drafts_and_attests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = _factored(tmp_path, monkeypatch)
    draft = ci.draft_provenance(
        setup.root,
        setup.release.config,
        "split",
        [f"@{OTHER}/before/old@0.1.0"],
        ["grammar", "categorial"],
    )
    pairs = draft["pairs"]
    assert isinstance(pairs, list)
    assert [item["relation"] for item in pairs if isinstance(item, dict)] == [
        "same",
        "renamed",
    ]
    assert "old.gone" in json.dumps(draft["unaccounted"])
    plan = setup.plan()
    assert [item.name for item in plan.provenance] == ["split", "factor"]
    workspace = plan.provenance[1].record
    assert workspace["witnesses"] == ({"uri": "claim:split", "cid": None},)
    assert workspace["target"] == {
        "uri": record_uri(DID, WORKSPACE_RELEASE_COLLECTION, "grammars:0.1.0"),
        "cid": None,
    }
    assert not setup.writes
    setup.publish()
    kinds = [kind for kind, _ in setup.writes]
    assert kinds[-5:] == [
        WORKSPACE_RELEASE_COLLECTION,
        DERIVATION_COLLECTION,
        ATTESTATION_COLLECTION,
        WORKSPACE_DERIVATION_COLLECTION,
        ATTESTATION_COLLECTION,
    ]
    setup.verify()
    setup.publish()
    assert [kind for kind, _ in setup.writes] == kinds


def test_gathered_one_publisher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gathered: JsonObject = {
        "name": "gather",
        "release": "0.1.0",
        "kind": "gathered",
        "sources": [f"@{DID}/grammars/{name}@0.1.0" for name in GRAMMARS],
    }
    setup = Scenario(tmp_path, monkeypatch, (gathered,))
    for member in setup.release.members:
        setup.release.publish(_entry(setup.release.identity, member))
    setup.plan()
    setup.publish()
    setup.verify()
    assert not list(setup.own.list_records(ATTESTATION_COLLECTION))


def test_single_account_package_derivation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = Scenario(tmp_path, monkeypatch, (_split(DID, evidence="none"),), index="")
    setup.publish_source(did=DID)
    setup.plan()
    setup.publish()
    setup.verify()
    assert setup.claim()
    assert not list(setup.own.list_records(WORKSPACE_DERIVATION_COLLECTION))


@pytest.mark.parametrize(
    ("mutation", "diagnostic"),
    [
        ("label", "provenance-label"),
        ("change", "provenance-change"),
        ("identical", "provenance-hidden-identity"),
        ("incomplete", "provenance-incomplete"),
        ("dead", "not a live version record"),
        ("witness", "unestablished"),
        ("kind", "two or more sources"),
        ("new", "has no source member"),
        ("target", "not a member"),
        ("draft", "unaccounted symbols"),
        ("index", "publisher and explicit index"),
    ],
)
def test_refusals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    diagnostic: str,
) -> None:
    split, factor = _split(), _factor()
    first = _pair("one", 0, "grammar.one", "same")
    second = _pair("two", 1, "categorial.second", "renamed")
    if mutation == "label":
        split["pairs"] = [_pair("one", 0, "grammar.one", "renamed"), second]
    if mutation == "change":
        split["pairs"] = [first, {**second, "relation": "adapted", "change": "minor"}]
    if mutation == "identical":
        split["pairs"] = [first]
    if mutation == "incomplete":
        del split["dropped"]
    if mutation == "witness":
        split.update(evidence="endorsement", endorsements=[OTHER])
    if mutation == "kind":
        factor["kind"] = "merged"
    if mutation == "new":
        del factor["new"]
    if mutation == "target":
        split["targets"] = ["grammars/other@0.1.0", "grammars/categorial@0.1.0"]
    if mutation == "draft":
        split["unaccounted"] = {
            "sources": [{"release": 0, "name": "old", "paths": ["old.gone"]}]
        }
    setup = Scenario(
        tmp_path,
        monkeypatch,
        (split, factor),
        index=OTHER if mutation == "index" else DID,
    )
    source = setup.publish_source()
    _workspace_record(setup.other, "before", (source,))
    if mutation == "change":
        setup.symbols["categorial"] = (
            _symbol("categorial", "second", "new", type_text="Nat"),
        )
    if mutation == "dead":
        del setup.other.records[COLLECTION, rkey_of(source.uri)]
    with pytest.raises(ci.CiError, match=diagnostic):
        setup.plan()
    assert not setup.writes


def test_plan_body_drift_fails_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = _factored(tmp_path, monkeypatch)
    setup.plan()
    changed = _split()
    changed["note"] = "Changed after approval"
    _write(setup.root, PATHS[0], changed)
    with pytest.raises(ci.CiError, match="differ from the tagged release"):
        setup.publish()
    assert not setup.writes


def test_cid_drift_fails_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = Scenario(tmp_path, monkeypatch, (_split(),))
    setup.publish_source()
    setup.plan()
    source = setup.other.get_record(COLLECTION, "before.old:0.1.0")
    assert source is not None and isinstance(source.value, dict)
    setup.other.put_record(
        COLLECTION, source.rkey, {**source.value, "extra": "CID changed"}
    )
    with pytest.raises(ci.CiError, match="differs from the approved plan"):
        setup.publish()
    assert not setup.writes


def test_resume_after_each_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = _factored(tmp_path, monkeypatch)
    setup.plan()
    setup.publish()
    expected_records = setup.own.records.copy()
    expected_writes = setup.writes.copy()
    assert len(list(setup.own.list_records(ATTESTATION_COLLECTION))) == 2
    for count in range(1, len(expected_writes) + 1):
        setup.own.records.clear()
        setup.writes.clear()
        setup.next_tid = 0
        setup.interrupt = count
        with pytest.raises(InterruptedError, match="interrupted after"):
            setup.publish()
        setup.interrupt = None
        setup.publish()
        setup.verify()
        assert setup.writes == expected_writes
        assert setup.own.records == expected_records


@pytest.mark.parametrize(
    "state", ["missing", "revoked", "disputed", "duplicate", "altered"]
)
def test_verify_refuses_bad_claims(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
) -> None:
    setup = _factored(tmp_path, monkeypatch)
    setup.plan()
    setup.publish()
    ref = setup.claim()
    key = rkey_of(ref)
    record = setup.own.get_record(DERIVATION_COLLECTION, key)
    assert record is not None and isinstance(record.value, dict)
    expected = state
    if state == "missing":
        del setup.own.records[DERIVATION_COLLECTION, key]
    if state == "revoked":
        revoke(setup.own, ProvenanceView(), ref, "Withdrawn")
    if state == "disputed":
        attest(setup.own, ProvenanceView(), ref, "disputes")
    if state == "duplicate":
        setup.own.create_record(DERIVATION_COLLECTION, setup.tid(), record.value)
    if state == "altered":
        setup.own.put_record(
            DERIVATION_COLLECTION, key, {**record.value, "note": "Changed"}
        )
        expected = "differs"
    with pytest.raises(ci.CiError, match=expected):
        setup.verify()


def test_pending_endorsement_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    claim = _split(evidence="endorsement")
    claim["endorsements"] = [OTHER]
    setup = Scenario(tmp_path, monkeypatch, (claim,), index="")
    setup.publish_source()
    setup.plan()
    setup.publish()
    capsys.readouterr()
    setup.verify()
    assert f"pending endorsement from {OTHER}" in capsys.readouterr().out
    endorse(setup.other, ProvenanceView(), setup.claim())
    setup.verify()
    assert "pending endorsement" not in capsys.readouterr().out


def test_attestation_requires_content_at_published_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = _factored(tmp_path, monkeypatch)
    setup.plan()
    actual = setup.release_interface

    def changed(
        release: atindex.PublishedVersion,
        cache: GitCache,
    ) -> tuple[InterfaceSymbol, ...]:
        if release.entry.name == "grammar":
            return (_symbol("grammar", "one", "different"),)
        return actual(release, cache)

    monkeypatch.setattr(ci_provenance, "release_interface", changed)
    with pytest.raises(ci.CiError, match="differs from the approved plan"):
        setup.publish()
    assert not list(setup.own.list_records(ATTESTATION_COLLECTION))


def test_a_plan_without_claims_lists_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = Scenario(tmp_path, monkeypatch, (), index="")
    plan = setup.plan()
    value = json.loads(plan.model_dump_json())
    del value["provenance"]
    assert (
        setup.release.plan_path.read_bytes()
        == json.dumps(value, sort_keys=True).encode()
    )
    setup.publish()
    setup.verify()


def test_old_declaration_inactive_at_next_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = Scenario(tmp_path, monkeypatch, (_split(),))
    setup.publish_source()
    setup.plan()
    setup.publish()
    before = setup.claim()
    expected_members = {
        key: record.cid
        for (collection, key), record in setup.own.records.items()
        if collection == COLLECTION
    }

    def verify_reused_members(
        identity: ci.ReleaseIdentity,
        members: tuple[ci.Member, ...],
        records: Mapping[str, atindex.PublishedVersion],
        environ: Mapping[str, str],
    ) -> None:
        assert {
            rkey_of(release.uri): release.cid for release in records.values()
        } == expected_members

    monkeypatch.setattr(ci, "install_as_consumer", verify_reused_members)
    config = setup.root / ci.CONFIG_PATH
    config.write_text(
        config.read_text().replace('version = "0.1.0"', 'version = "0.2.0"')
    )
    commit = commit_all(setup.root, "release grammars 0.2.0", tag="v0.2.0")
    git(setup.root, "update-ref", "refs/remotes/origin/main", commit)
    setup.release.config = ci.read_config(setup.root)
    setup.release.environ.update(_event(tmp_path, "v0.2.0", commit))
    setup.release.identity = ci.release_identity(
        setup.root,
        setup.release.config,
        setup.release.environ,
    )
    assert not setup.plan().provenance
    setup.publish()
    setup.verify()
    assert before == setup.claim()
    assert len(list(setup.own.list_records(ATTESTATION_COLLECTION))) == 1


def test_file_provenance_uses_blob_at_full_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    isolate_git(monkeypatch, tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    (source / "rules.txt").write_text("a rule\n", encoding="utf-8")
    commit = commit_all(source, "record the source rule")
    claim: JsonObject = {
        "name": "from_file",
        "release": "0.1.0",
        "kind": "package",
        "targets": ["grammars/grammar@0.1.0"],
        "fileSources": [f"{source.as_uri()}@{commit}:rules.txt"],
        "fromFiles": [{"file": 0, "target": {"release": 0, "path": "grammar.one"}}],
    }
    setup = Scenario(tmp_path, monkeypatch, (claim,))
    planned = setup.plan()
    assert git(source, "rev-parse", f"{commit}:rules.txt") in json.dumps(
        planned.provenance[0].record
    )
    setup.publish()
    setup.verify()


def test_revoked_attestation_is_not_recreated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = Scenario(tmp_path, monkeypatch, (_split(),))
    setup.publish_source()
    setup.plan()
    setup.publish()
    (record,) = setup.own.list_records(ATTESTATION_COLLECTION)
    ref = record_uri(DID, ATTESTATION_COLLECTION, record.rkey)
    revoke(setup.own, ProvenanceView(), ref, "Withdrawn")
    with pytest.raises(ci.CiError, match="attestation was revoked"):
        setup.verify()
    before = setup.own.records.copy()
    with pytest.raises(ci.CiError, match="attestation was revoked"):
        setup.publish()
    assert setup.own.records == before


def test_verify_refuses_another_workspace_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = _factored(tmp_path, monkeypatch)
    setup.plan()
    setup.publish()
    (record,) = setup.own.list_records(WORKSPACE_DERIVATION_COLLECTION)
    assert isinstance(record.value, dict)
    setup.own.create_record(
        WORKSPACE_DERIVATION_COLLECTION,
        setup.tid(),
        {**record.value, "sources": []},
    )
    with pytest.raises(ci.CiError, match="differs from the declared claim"):
        setup.verify()


def test_factored_release_uses_existing_succession(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factor = _factor()
    successor_claim = record_uri(DID, SUCCESSION_COLLECTION, "3n4tbz7jlll23")
    factor["witnesses"] = ["split", successor_claim]
    del factor["new"]
    setup = Scenario(tmp_path, monkeypatch, (_split(), factor))
    old_split = setup.publish_source()
    old_ccg = setup.publish_source("ccg", version="0.0.9")
    _workspace_record(setup.other, "before", (old_split, old_ccg))
    successor = PackageName(member="ccg", workspace="grammars")
    setup.own.create_record(
        WORKSPACE_COLLECTION, "grammars", workspace_value("grammars")
    )
    setup.own.create_record(
        PACKAGE_COLLECTION,
        successor.key(),
        atindex.package_record(
            successor,
            setup.release.identity.git,
            workspace=record_uri(DID, WORKSPACE_COLLECTION, "grammars"),
        ),
    )
    succession = atlineage.claim_succession(
        setup.own,
        ProvenanceView(),
        package_uri(OTHER, PackageName(member="ccg", workspace="before")),
        package_uri(DID, successor),
    )
    assert succession.claim.uri == successor_claim
    attest(
        setup.own,
        ProvenanceView(),
        successor_claim,
        "attests",
        stands_for=[OTHER],
    )
    setup.plan()
    setup.publish()
    setup.verify()
    assert len(list(setup.own.list_records(SUCCESSION_COLLECTION))) == 1


def test_package_move_with_republication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    declaration = {
        "name": "move_grammar",
        "release": "0.1.0",
        "kind": "package_move",
        "sources": [
            f"@{OTHER}/grammars/grammar@0.0.9",
            f"@{OTHER}/grammars/grammar@0.1.0",
        ],
        "targets": ["grammars/grammar@0.1.0"],
        "republish": ["0.1.0"],
        "evidence": "index",
    }
    setup = Scenario(tmp_path, monkeypatch, (declaration,))
    setup.publish_source("grammar", version="0.0.9", workspace="grammars")
    member = next(m for m in setup.release.members if m.name == "grammar")
    entry = _entry(setup.release.identity, member)
    atindex.Publisher(setup.other).publish(entry)
    (planned,) = setup.plan().provenance
    assert planned.record["$type"] == SUCCESSION_COLLECTION
    assert len(setup.writes) == 0
    setup.publish()
    setup.publish()
    setup.verify()
    claim = ProvenanceView().succession_claim(setup.claim(SUCCESSION_COLLECTION))
    assert [rkey_of(item.release.uri) for item in claim.carried] == [
        "grammars.grammar:0.0.9",
        "grammars.grammar:0.1.0",
    ]
    copied = claim.carried[1].republished
    assert copied is not None
    current = atindex.Publisher(setup.own).version(member.identity(), VERSION)
    assert (copied.uri, copied.cid) == (current.uri, current.cid)
    assert len(list(setup.own.list_records(ATTESTATION_COLLECTION))) == 1


def test_workspace_move_pending_endorsement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    declaration = {
        "name": "move_grammars",
        "release": "0.1.0",
        "kind": "workspace_move",
        "sources": [f"@{OTHER}/grammars@0.0.9"],
        "evidence": "endorsement",
        "endorsements": [OTHER],
    }
    setup = Scenario(tmp_path, monkeypatch, (declaration,))
    source = setup.publish_source("grammar", version="0.0.9", workspace="grammars")
    _workspace_record(
        setup.other, "grammars", (source,), version=Version.parse("0.0.9")
    )
    setup.plan()
    setup.publish()
    setup.verify()
    uri = setup.claim(SUCCESSION_COLLECTION)
    expected = record_uri(DID, WORKSPACE_COLLECTION, "grammars")
    view = ProvenanceView()
    assert view.succession_claim(uri).successor.uri == expected
    assert f"qvr provenance endorse {uri}" in capsys.readouterr().out
    endorse(setup.other, view, uri)
    setup.verify()
    assert "pending endorsement" not in capsys.readouterr().out


def test_move_rejects_changed_republication_before_any_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    declaration = {
        "name": "move_grammar",
        "release": "0.1.0",
        "kind": "package_move",
        "sources": [f"@{OTHER}/before/grammar@0.1.0"],
        "targets": ["grammars/grammar@0.1.0"],
        "republish": ["0.1.0"],
        "evidence": "index",
    }
    setup = Scenario(tmp_path, monkeypatch, (declaration,))
    setup.publish_source("grammar")
    with pytest.raises(ci.CiError, match="not content-identical"):
        setup.plan()
    assert len(setup.writes) == 0


def test_factored_release_uses_package_move_declared_in_the_same_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factor = _factor()
    factor["witnesses"] = ["split", "move_ccg"]
    del factor["new"]
    move = {
        "name": "move_ccg",
        "release": "0.1.0",
        "kind": "package_move",
        "sources": [f"@{OTHER}/before/ccg@0.0.9"],
        "targets": ["grammars/ccg@0.1.0"],
        "evidence": "index",
    }
    setup = Scenario(tmp_path, monkeypatch, (_split(), move, factor))
    old_split = setup.publish_source()
    old_ccg = setup.publish_source("ccg", version="0.0.9")
    _workspace_record(setup.other, "before", (old_split, old_ccg))
    setup.plan()
    setup.publish()
    setup.verify()
    assert len(list(setup.own.list_records(SUCCESSION_COLLECTION))) == 1
    assert len(list(setup.own.list_records(WORKSPACE_DERIVATION_COLLECTION))) == 1


def test_merging_two_workspaces_moves_their_members(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Within one account, a member moves to another workspace by its own claim."""
    moves: list[JsonObject] = [
        {
            "name": f"move_{member}",
            "release": "0.1.0",
            "kind": "package_move",
            "sources": [f"@{DID}/{workspace}/{member}@0.0.9"],
            "targets": [f"grammars/{member}@0.1.0"],
        }
        for workspace, member in (("syntax", "grammar"), ("categories", "categorial"))
    ]
    merge: JsonObject = {
        "name": "merge_grammars",
        "release": "0.1.0",
        "kind": "merged",
        "sources": [f"@{DID}/syntax@0.0.9", f"@{DID}/categories@0.0.9"],
        "witnesses": ["move_grammar", "move_categorial"],
        "new": ["grammars/ccg@0.1.0"],
    }
    setup = Scenario(tmp_path, monkeypatch, (*moves, merge))
    earlier = Version.parse("0.0.9")
    for workspace, member in (("syntax", "grammar"), ("categories", "categorial")):
        released = setup.publish_source(
            member, did=DID, version=earlier.render(), workspace=workspace
        )
        _workspace_record(setup.own, workspace, (released,), version=earlier)
    setup.plan()
    setup.publish()
    setup.verify()
    assert len(list(setup.own.list_records(WORKSPACE_DERIVATION_COLLECTION))) == 1
    assert len(list(setup.own.list_records(SUCCESSION_COLLECTION))) == 2
    assert not list(setup.own.list_records(DERIVATION_COLLECTION))


def test_a_move_changes_the_account_or_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    move: JsonObject = {
        "name": "stay",
        "release": "0.1.0",
        "kind": "package_move",
        "sources": [f"@{DID}/grammars/grammar@0.0.9"],
        "targets": ["grammars/grammar@0.1.0"],
    }
    setup = Scenario(tmp_path, monkeypatch, (move,))
    setup.publish_source("grammar", did=DID, version="0.0.9", workspace="grammars")
    with pytest.raises(ci.CiError, match="another account or another workspace"):
        setup.plan()


@pytest.mark.parametrize(
    "target", ["grammar@0.1.0", f"@{DID}/grammars/grammar@0.1.0", "other/grammar@0.1.0"]
)
def test_a_target_is_named_whole_without_its_publisher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    claim = {**_split(), "targets": [target, "grammars/categorial@0.1.0"]}
    setup = Scenario(tmp_path, monkeypatch, (claim,))
    setup.publish_source()
    with pytest.raises(ci.CiError, match="not a member|names a publisher"):
        setup.plan()
