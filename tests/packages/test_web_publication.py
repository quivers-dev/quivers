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
