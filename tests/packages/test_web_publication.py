"""Run the index's CI planner against local git and the test PDS."""

import runpy
from pathlib import Path

import pytest

pytest.importorskip("lairs")

from tests.packages._network import ALICE, BOB, INDEX, fake_network  # noqa: E402
from tests.packages._support import (  # noqa: E402
    bare_clone,
    commit_all,
    package_manifest,
    write_package,
)


def test_publication_check_is_read_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner = Path(__file__).parents[2] / "tools/package-index/check_publication.py"
    check = runpy.run_path(str(runner))["check"]
    monkeypatch.setenv("HOME", str(tmp_path))
    for network in fake_network(monkeypatch, tmp_path):
        releases = []
        for did, name in [(ALICE, "models"), (BOB, "core")]:
            source = tmp_path / name
            write_package(
                source,
                package_manifest(name, "0.1.0", modules=(name,)),
                {
                    name: "export define value() : Real !{} =\n    return 0.0\n",
                },
            )
            commit_all(source, name, tag="v0.1.0")
            url = bare_clone(source, tmp_path / (name + ".git"))
            request = {
                "action": "package",
                "name": name,
                "version": "0.1.0",
                "git": url,
                "commit": "v0.1.0",
                "did": did,
            }
            first, second = check(request)["records"]
            repo = network.repository(did)
            assert repo.get_record(first[0], first[1]) is None
            assert second[2]["package"]["cid"] == "(dry run)"
            assert second[2]["modules"][0]["core"]
            owner = repo.create_record(*first)
            second[2]["package"]["cid"] = owner.cid
            repo.create_record(*second)
            releases.append(f"at://{did}/{second[0]}/{second[1]}")
        plan = {"did": BOB, "trust": [INDEX]}
        draft = check(
            {
                **plan,
                "action": "derive",
                "sources": releases[:1],
                "targets": releases[1:],
            }
        )["report"]["draft"]
        assert draft["pairs"][0]["relation"] == "same"
        draft["complete"] = [0]
        [(collection, key, record)] = check(
            {**plan, "action": "mapping", "draft": draft}
        )["records"]
        assert network.repository(BOB).get_record(collection, key) is None
        network.repository(BOB).create_record(collection, key, record)
        claim = f"at://{BOB}/{collection}/{key}"
        [(kind, _, endorsement)] = check(
            {**plan, "did": ALICE, "action": "endorse", "subject": claim}
        )["records"]
        assert endorsement["subject"]["uri"] == claim
        assert not network.keys(ALICE, kind)
        report = check({**plan, "action": "verify", "subject": claim})["report"]
        assert report["claims"][0]["establishment"]["state"] == "claimed"


def test_mirror_requires_the_exact_historical_record_and_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from quivers.packages.git import GitCache

    runner = Path(__file__).parents[2] / "tools/package-index/check_publication.py"
    check = runpy.run_path(str(runner))["check"]
    monkeypatch.setenv("HOME", str(tmp_path))
    for network in fake_network(monkeypatch, tmp_path):
        source = tmp_path / "models"
        write_package(
            source,
            package_manifest("models", "0.1.0", modules=("models",)),
            {"models": "export define value() : Real !{} =\n    return 0.0\n"},
        )
        commit = commit_all(source, "publish", tag="v0.1.0")
        url = bare_clone(source, tmp_path / "models.git")
        alternate = "https://github.com/demo/alternate"
        cache = GitCache(tmp_path / ".cache/quivers/packages")
        cache.mirror_path(alternate).parent.mkdir(parents=True, exist_ok=True)
        bare_clone(source, cache.mirror_path(alternate))
        identity, version = check(
            {
                "action": "package",
                "did": ALICE,
                "name": "models",
                "version": "0.1.0",
                "git": url,
                "commit": commit,
            }
        )["records"]
        repo = network.repository(ALICE)
        version[2]["package"]["cid"] = repo.create_record(*identity).cid
        saved = repo.create_record(*version)
        uri = f"at://{ALICE}/{version[0]}/{version[1]}"
        proposal = {
            "original": url,
            "alternate": alternate,
            "release": {"uri": uri, "cid": saved.cid},
            "commit": commit,
            "subdir": "",
        }
        request = {"action": "mirrors", "did": BOB, "proposals": [proposal]}
        plan = check(request)
        assert not plan["records"]
        assert plan["report"][0]["result"] == "pins-match"
        for change in (
            {"release": {"uri": uri, "cid": "stale"}},
            {"subdir": "other"},
            {"commit": "0" * 40},
        ):
            with pytest.raises(ValueError, match="source pins changed"):
                check({**request, "proposals": [{**proposal, **change}]})
