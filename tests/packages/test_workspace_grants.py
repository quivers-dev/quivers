"""Granting, requesting, and withdrawing the names of packages and workspaces."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("lairs.atproto")

from quivers.cli import main  # noqa: E402
from quivers.packages import atindex  # noqa: E402
from quivers.packages._grant_requests import (  # noqa: E402
    Review,
    pending_reviews,
    request_grant,
    request_key,
    withdraw_granted,
)
from quivers.packages.atindex import Publisher  # noqa: E402
from quivers.packages.atnames import (  # noqa: E402
    ENTRY_COLLECTION,
    REQUEST_COLLECTION,
    WORKSPACE_COLLECTION,
    WORKSPACE_ENTRY_COLLECTION,
    WORKSPACE_REQUEST_COLLECTION,
    PackageName,
    package_uri,
)
from quivers.packages.atrepo import actor_of  # noqa: E402
from quivers.packages.derivation_lens import (  # noqa: E402
    DerivationRelease,
    TargetDependency,
)
from quivers.packages.derivation_migration import granting_index  # noqa: E402
from quivers.packages.index import PackageIndexError  # noqa: E402
from quivers.packages.manifest import parse_manifest  # noqa: E402
from quivers.packages.release import ReleaseError, grant  # noqa: E402
from quivers.packages.versions import Version  # noqa: E402

from tests.packages._network import (  # noqa: E402
    ALICE,
    BOB,
    INDEX,
    INDEX_DID,
    FakeNetwork,
    fake_network,
)
from tests.packages._records import (  # noqa: E402
    publish_version,
    release_workspace,
    workspace_uri,
)

WORLDS = PackageName(member="worlds", workspace="logics")
COUNTS = PackageName(member="counts")
LOGICS = workspace_uri(ALICE, "logics")


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    for fake in fake_network(monkeypatch, tmp_path):
        monkeypatch.setattr(
            atindex,
            "connect_owned_repository",
            lambda url=None, *, _fake=fake: _fake.repository(
                actor_of(url) if url else ALICE
            ),
        )
        yield fake


def _run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["qvr", *arguments])
    return main()


def _logics(network: FakeNetwork) -> None:
    publish_version(network, ALICE, WORLDS, "1.0.0")
    release_workspace(network, ALICE, "logics", "1.0.0", {"worlds": "1.0.0"})


def test_granting_a_workspace_writes_its_entry_and_refuses_its_members(
    network: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    index = network.repository(INDEX_DID)
    publish_version(network, ALICE, WORLDS, "1.0.0")
    with pytest.raises(ReleaseError, match="is not released"):
        grant(INDEX, "@alice.test/logics", workspace=True, repository=index)
    release_workspace(network, ALICE, "logics", "1.0.0", {"worlds": "1.0.0"})
    with pytest.raises(ReleaseError, match="grant --workspace @alice.test/logics"):
        grant(INDEX, "@alice.test/logics/worlds", repository=index)
    with pytest.raises(ReleaseError, match="names the package worlds"):
        grant(INDEX, "@alice.test/logics/worlds", workspace=True, repository=index)
    with pytest.raises(ReleaseError, match="names no publisher"):
        grant(INDEX, "logics", workspace=True, repository=index)
    with pytest.raises(ReleaseError, match="is not published"):
        grant(INDEX, "@alice.test/logics", repository=index)
    assert network.keys(INDEX_DID, WORKSPACE_ENTRY_COLLECTION) == ()
    monkeypatch.setattr(
        "quivers.packages.release.connect_owned_repository",
        lambda url: network.repository(actor_of(url)),
    )
    assert _run(monkeypatch, "grant", INDEX, "--workspace", "@alice.test/logics") == 0
    assert f"granted logics to the workspace {LOGICS}" in capsys.readouterr().out
    value = network.value(INDEX_DID, WORKSPACE_ENTRY_COLLECTION, "logics")
    assert (value["workspace"], value["status"]) == (LOGICS, "active")
    assert network.keys(INDEX_DID, ENTRY_COLLECTION) == ()
    # A package of no workspace cannot take a workspace's name.
    publish_version(network, BOB, PackageName(member="logics"), "1.0.0")
    with pytest.raises(PackageIndexError, match="not to both"):
        grant(INDEX, "@bob.test/logics", repository=index)


@pytest.mark.parametrize(
    "arguments",
    [
        ("grant",),
        ("grant", INDEX),
        ("grant", INDEX, "@alice.test/counts", "--workspace", "@alice.test/logics"),
        ("grant", "@alice.test/counts", "@alice.test/logics"),
    ],
)
def test_qvr_grant_needs_one_package_or_workspace(
    network: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: tuple[str, ...],
) -> None:
    assert _run(monkeypatch, *arguments) == 2
    assert "name one package" in capsys.readouterr().err
    assert not network.records


def test_a_workspace_request_is_reviewed_granted_and_withdrawn(
    network: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _logics(network)
    publish_version(network, ALICE, COUNTS, "0.1.0")
    owner, index = network.repository(ALICE), network.repository(INDEX_DID)
    assert (
        _run(monkeypatch, "request-grant", "--workspace", "logics", "--index", INDEX)
        == 0
    )
    capsys.readouterr()
    key = request_key(INDEX_DID, LOGICS)
    value = network.value(ALICE, WORKSPACE_REQUEST_COLLECTION, key)
    assert value["workspace"] == {
        "uri": LOGICS,
        "cid": network.cid(ALICE, WORKSPACE_COLLECTION, "logics"),
    }
    request_grant(INDEX, "counts")
    workspace, package = (
        Review(
            index=INDEX_DID,
            publisher=ALICE,
            kind="workspace",
            name="logics",
            version="1.0.0",
        ),
        Review(
            index=INDEX_DID,
            publisher=ALICE,
            kind="package",
            name="counts",
            version="0.1.0",
        ),
    )
    assert list(pending_reviews(index, owner)) == [package, workspace]
    assert workspace.arguments() == f"--workspace @{ALICE}/logics"
    notify = ("notify-grants", "--index", INDEX, "--publisher", ALICE)
    assert _run(monkeypatch, *notify, "--dry-run") == 0
    assert f"pending workspace @{ALICE}/logics 1.0.0" in capsys.readouterr().out
    # Nothing is withdrawn before the index decides.
    assert withdraw_granted(index, owner) == ()
    grant(INDEX, "@alice.test/logics", workspace=True, repository=index)
    assert list(pending_reviews(index, owner)) == [package]
    assert withdraw_granted(index, owner) == (
        f"at://{ALICE}/{WORKSPACE_REQUEST_COLLECTION}/{key}",
    )
    assert network.keys(ALICE, WORKSPACE_REQUEST_COLLECTION) == ()
    assert len(network.keys(ALICE, REQUEST_COLLECTION)) == 1


def test_a_workspace_review_mail_states_what_the_grant_gives(
    network: FakeNetwork, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _logics(network)
    request_grant(INDEX, "logics", workspace=True)
    monkeypatch.setenv("QVR_SMTP_HOST", "mail.test")
    monkeypatch.setenv("QVR_SMTP_FROM", "registry@quivers.dev")
    monkeypatch.delenv("QVR_SMTP_USERNAME", raising=False)
    monkeypatch.delenv("QVR_SMTP_PASSWORD", raising=False)
    with patch("smtplib.SMTP_SSL") as tls:
        assert (
            _run(
                monkeypatch,
                "notify-grants",
                "--index",
                INDEX,
                "--publisher",
                ALICE,
                "--email",
                "grants@example.org",
                "--state",
                str(tmp_path / "reviews.sqlite"),
            )
            == 0
        )
        sent = tls.return_value.__enter__.return_value.send_message.call_args.args[0]
    assert str(sent["Subject"]) == "Quivers grant review for the workspace logics"
    body = sent.get_content()
    assert "every package its releases list official" in body
    assert f"qvr grant at://{INDEX_DID} --workspace @{ALICE}/logics" in body


def test_requests_refuse_members_granted_names_and_the_index_itself(
    network: FakeNetwork,
) -> None:
    _logics(network)
    publish_version(network, ALICE, COUNTS, "0.1.0")
    with pytest.raises(PackageIndexError, match="request it with --workspace logics"):
        request_grant(INDEX, "logics/worlds")
    with pytest.raises(PackageIndexError, match="is not a workspace name"):
        request_grant(INDEX, "logics/worlds", workspace=True)
    with pytest.raises(PackageIndexError, match="needs an available release"):
        request_grant(INDEX, "planets", workspace=True)
    with pytest.raises(PackageIndexError, match="is the index"):
        request_grant("at://alice.test", "counts")
    index = network.repository(INDEX_DID)
    grant(INDEX, "@alice.test/logics", workspace=True, repository=index)
    # The name is taken for a package as well as for the workspace.
    publish_version(network, ALICE, PackageName(member="logics"), "1.0.0")
    for workspace in (True, False):
        with pytest.raises(
            PackageIndexError, match="already grants logics to a workspa"
        ):
            request_grant(INDEX, "logics", workspace=workspace)
    assert network.keys(ALICE, REQUEST_COLLECTION) == ()
    assert network.keys(ALICE, WORKSPACE_REQUEST_COLLECTION) == ()


def test_stale_and_foreign_workspace_requests_are_not_reviewed(
    network: FakeNetwork,
) -> None:
    _logics(network)
    owner, index = network.repository(ALICE), network.repository(INDEX_DID)
    request_grant(INDEX, "logics", workspace=True)
    key = request_key(INDEX_DID, LOGICS)
    value = network.value(ALICE, WORKSPACE_REQUEST_COLLECTION, key)
    network.put(BOB, WORKSPACE_REQUEST_COLLECTION, key, value)
    assert not list(pending_reviews(index, network.repository(BOB)))
    member = package_uri(ALICE, WORLDS)
    for changed in (
        {"workspace": {"uri": LOGICS, "cid": "stale"}},
        {"workspace": {"uri": member, "cid": "stale"}},
        {"createdAt": "2026-01-01T00:00:00"},
        {"index": BOB},
    ):
        network.put(ALICE, WORKSPACE_REQUEST_COLLECTION, key, {**value, **changed})
        assert not list(pending_reviews(index, owner)), changed
    network.put(ALICE, WORKSPACE_REQUEST_COLLECTION, key, value)
    assert len(list(pending_reviews(index, owner))) == 1


def test_a_yanked_package_has_nothing_to_review(network: FakeNetwork) -> None:
    published = publish_version(network, ALICE, COUNTS, "0.1.0")
    request_grant(INDEX, "counts")
    Publisher(network.repository(ALICE)).yank(
        COUNTS, published.entry.version, yanked=True
    )
    reviews = pending_reviews(network.repository(INDEX_DID), network.repository(ALICE))
    assert not list(reviews)


def test_a_migrated_dependency_is_named_by_the_index_that_grants_its_workspace(
    network: FakeNetwork,
) -> None:
    """A target whose workspace is granted depends on the index, named whole."""
    name = PackageName(member="worlds", workspace="logics")
    published = publish_version(network, ALICE, name, "0.1.0")
    release = DerivationRelease(
        uri=published.uri,
        cid=published.cid,
        name="worlds",
        version=Version.parse("0.1.0"),
    )
    manifest = parse_manifest(
        '[package]\nname = "app"\nversion = "0.1.0"\n\n'
        '[indexes]\nlab = "at://index.test"\n'
    )
    release_workspace(network, ALICE, "logics", "0.1.0", {"worlds": "0.1.0"})
    assert granting_index(manifest, release) == ""
    grant(
        "at://index.test",
        "@alice.test/logics",
        workspace=True,
        repository=network.repository(INDEX_DID),
    )
    assert granting_index(manifest, release) == "lab"
    target = TargetDependency(
        name="worlds", version=release.version, publisher=ALICE, workspace="logics"
    )
    assert target.fields()["package"] == f"@{ALICE}/logics/worlds"
    assert target.with_(index="lab").fields() == {
        "version": "0.1.0",
        "package": "logics/worlds",
        "index": "lab",
    }
