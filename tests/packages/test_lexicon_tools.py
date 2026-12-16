"""Publishing the lexicons as schema records, and checking what is published.

The tools run against the fake network through lairs' real XRPC client, with
the index account standing in for quivers.dev. DNS is a dictionary.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

from quivers.packages._atproto_transport import PdsRepository  # noqa: E402
from quivers.packages.index import PackageIndexError  # noqa: E402
from tests.packages._lexicons import LEXICONS  # noqa: E402
from tests.packages._network import INDEX_DID, FakeNetwork, fake_network  # noqa: E402
from tools.lexicons import check as check_tool  # noqa: E402
from tools.lexicons import evolution as evolution_tool  # noqa: E402
from tools.lexicons import publish as publish_tool  # noqa: E402
from tools.lexicons.evolution import read_tree  # noqa: E402
from tools.lexicons.publish import (  # noqa: E402
    SCHEMA_COLLECTION,
    plan,
    publish,
    schema_record,
    txt_records,
)

AUTHORITIES = (
    "_lexicon.actor.quivers.dev",
    "_lexicon.index.quivers.dev",
    "_lexicon.package.quivers.dev",
    "_lexicon.provenance.quivers.dev",
    "_lexicon.workspace.quivers.dev",
)


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


def _dns(did: str) -> dict[str, tuple[str, ...]]:
    return {name: (f"did={did}",) for name in AUTHORITIES}


def test_publishing_writes_one_schema_record_per_lexicon(network: FakeNetwork) -> None:
    tree = read_tree(LEXICONS)
    repository = network.repository(INDEX_DID)
    assert {change.action for change in plan(repository, tree)} == {"create"}
    publish(repository, tree)
    assert network.keys(INDEX_DID, SCHEMA_COLLECTION) == tuple(sorted(tree))
    for nsid, document in tree.items():
        value = network.value(INDEX_DID, SCHEMA_COLLECTION, nsid)
        assert value["$type"] == SCHEMA_COLLECTION
        assert {key: item for key, item in value.items() if key != "$type"} == document
    assert {change.action for change in plan(repository, tree)} == {"unchanged"}
    assert tuple(record.name for record in txt_records(tree, INDEX_DID)) == AUTHORITIES
    assert {record.value for record in txt_records(tree, INDEX_DID)} == {
        f"did={INDEX_DID}"
    }


def test_an_allowed_change_updates_the_record_in_place(network: FakeNetwork) -> None:
    tree = read_tree(LEXICONS)
    repository = network.repository(INDEX_DID)
    publish(repository, tree)
    changed = copy.deepcopy(tree)
    changed["dev.quivers.package.yank"]["description"] = "Another description."
    [update] = [
        change for change in plan(repository, changed) if change.action != "unchanged"
    ]
    assert (update.nsid, update.action, update.problems) == (
        "dev.quivers.package.yank",
        "update",
        (),
    )
    publish(repository, changed)
    assert network.value(INDEX_DID, SCHEMA_COLLECTION, "dev.quivers.package.yank") == (
        schema_record(changed["dev.quivers.package.yank"])
    )


def test_a_breaking_change_is_never_published(network: FakeNetwork) -> None:
    tree = read_tree(LEXICONS)
    repository = network.repository(INDEX_DID)
    publish(repository, tree)
    before = dict(network.records)
    broken = copy.deepcopy(tree)
    record = broken["dev.quivers.package.yank"]["defs"]["main"]["record"]  # type: ignore[index]
    record["required"].append("reason")  # type: ignore[index,union-attr]
    record["properties"]["reason"] = {"type": "string"}  # type: ignore[index]
    broken["dev.quivers.package.metadata"]["description"] = "Changed too."
    with pytest.raises(PackageIndexError, match="fields became required: reason"):
        publish(repository, broken)
    assert network.records == before


def test_dry_run_prints_the_plan_and_the_txt_records(
    network: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        publish_tool, "connect_repository", lambda url: network.repository("index.test")
    )
    owned: list[str] = []
    monkeypatch.setattr(publish_tool, "connect_owned_repository", owned.append)
    assert publish_tool.main(["--account", "at://index.test", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "would create dev.quivers.package.version" in out
    for name in AUTHORITIES:
        assert f'{name} TXT "did={INDEX_DID}"' in out
    assert owned == []
    assert network.keys(INDEX_DID, SCHEMA_COLLECTION) == ()


def test_publishing_signs_in_as_the_account(
    network: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    accounts: list[str] = []

    def owned(url: str) -> PdsRepository:
        accounts.append(url)
        return network.repository("index.test")

    monkeypatch.setattr(publish_tool, "connect_owned_repository", owned)
    assert publish_tool.main(["--account", "at://index.test"]) == 0
    assert accounts == ["at://index.test"]
    assert "create dev.quivers.provenance.endorsement" in capsys.readouterr().out
    assert len(network.keys(INDEX_DID, SCHEMA_COLLECTION)) == len(read_tree(LEXICONS))


def test_check_finds_no_drift_after_publishing(network: FakeNetwork) -> None:
    tree = read_tree(LEXICONS)
    repository = network.repository(INDEX_DID)
    publish(repository, tree)
    dns = _dns(INDEX_DID)
    assert (
        check_tool.published_drift(repository, tree, lambda name: dns.get(name, ()))
        == ()
    )


def test_check_reports_each_kind_of_drift(network: FakeNetwork) -> None:
    tree = read_tree(LEXICONS)
    repository = network.repository(INDEX_DID)
    publish(repository, tree)
    dns = _dns(INDEX_DID)
    dns["_lexicon.provenance.quivers.dev"] = ("did=did:plc:someoneelse",)
    del dns["_lexicon.actor.quivers.dev"]
    network.delete(INDEX_DID, SCHEMA_COLLECTION, "dev.quivers.package.yank")
    edited = dict(
        network.value(INDEX_DID, SCHEMA_COLLECTION, "dev.quivers.index.entry")
    )
    edited["description"] = "Edited on the PDS."
    network.put(INDEX_DID, SCHEMA_COLLECTION, "dev.quivers.index.entry", edited)
    drift = check_tool.published_drift(repository, tree, lambda name: dns.get(name, ()))
    assert {(item.subject, item.problem) for item in drift} == {
        (
            "_lexicon.actor.quivers.dev",
            f"expected did={INDEX_DID}, found no TXT record",
        ),
        (
            "_lexicon.provenance.quivers.dev",
            f"expected did={INDEX_DID}, found did=did:plc:someoneelse",
        ),
        ("dev.quivers.package.yank", "no schema record is published"),
        ("dev.quivers.index.entry", "the published record differs from the file"),
    }


def test_check_published_exits_nonzero_on_drift(
    network: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        check_tool, "connect_repository", lambda url: network.repository("index.test")
    )
    dns = _dns(INDEX_DID)
    assert (
        check_tool.main(
            ["--account", "at://index.test"],
            resolver=lambda name: dns.get(name, ()),
        )
        == 1
    )
    assert "no schema record is published" in capsys.readouterr().err
    publish(network.repository(INDEX_DID), read_tree(LEXICONS))
    assert (
        check_tool.main(
            ["--account", "at://index.test"],
            resolver=lambda name: dns.get(name, ()),
        )
        == 0
    )


def test_check_evolution_against_a_baseline_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = tmp_path / "baseline"
    for path in LEXICONS.rglob("*.json"):
        target = baseline / path.relative_to(LEXICONS)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(path.read_text())
    assert evolution_tool.main(["--baseline", str(baseline)]) == 0
    version = baseline / "dev" / "quivers" / "package" / "version.json"
    document = json.loads(version.read_text())
    del document["defs"]["main"]["record"]["properties"]["workspaces"]
    document["defs"]["main"]["record"]["properties"]["name"]["maxLength"] = 128
    version.write_text(json.dumps(document))
    capsys.readouterr()
    assert evolution_tool.main(["--baseline", str(baseline)]) == 1
    assert "size limit maxLength changed from 128 to 256" in capsys.readouterr().err
