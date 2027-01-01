"""Checking authored provenance declarations before their release exists."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.packages.atnames import COLLECTION
from quivers.packages.atrepo import JsonObject, JsonValue
from tests.packages._support import git
from tests.packages.test_ci_provenance import (
    Scenario,
    _factor,
    _pair,
    _split,
    _symbol,
    _workspace_record,
)


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Scenario:
    """An untagged repository that lists no claim, with an adapted export.

    ``old.two`` is a Real computation and ``categorial.second`` a Nat one, so
    a dependent of the first breaks on the second: the change is major.
    ``grammar.shape`` shares its path with no source and is a family.
    """
    setup = Scenario(tmp_path, monkeypatch, ())
    git(setup.root, "tag", "--delete", "v0.1.0")
    for name in [name for name in os.environ if name.startswith("GITHUB_")]:
        monkeypatch.delenv(name)
    setup.symbols["categorial"] = (
        _symbol("categorial", "second", "new", type_text="Nat"),
    )
    setup.symbols["grammar"] = (
        *setup.symbols["grammar"],
        _symbol("grammar", "shape", "4").with_(kind="family"),
    )
    source = setup.publish_source()
    _workspace_record(setup.other, "before", (source,))
    return setup


def _claim(second: JsonObject) -> JsonObject:
    """The split, whose second pair is given."""
    return {**_split(), "pairs": [_unlabeled("one", 0, "grammar.one"), second]}


def _unlabeled(source: str, release: int, target: str) -> JsonObject:
    """A pair that states neither its relation nor its change."""
    pair = _pair(source, release, target, "same")
    del pair["relation"]
    return pair


def _check(
    setup: Scenario, capsys: pytest.CaptureFixture[str], *claims: JsonObject
) -> tuple[int, str, str]:
    """Run the command on claims written to files the configuration omits."""
    files: list[str] = []
    for claim in claims:
        file = setup.root / "review" / f"{claim['name']}.json"
        file.parent.mkdir(exist_ok=True)
        file.write_text(json.dumps(claim), encoding="utf-8")
        files.append(str(file))
    capsys.readouterr()
    status = main(["ci", "provenance-check", "--root", str(setup.root), *files])
    found = capsys.readouterr()
    assert not setup.writes
    return status, found.out, found.err


def _pairs(out: str) -> list[JsonValue]:
    """The pairs of the one declaration printed."""
    value = json.loads(out)
    assert isinstance(value, dict)
    return value["pairs"]


def test_an_unlisted_claim_is_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The relation and the change are computed, and the rest is as written."""
    setup = _setup(tmp_path, monkeypatch)
    second = {**_unlabeled("two", 1, "categorial.second"), "note": "Now a count"}
    claim = _claim(second)
    status, out, err = _check(setup, capsys, claim)
    assert (status, err) == (0, "")
    assert json.loads(out) == {
        **claim,
        "pairs": [
            _pair("one", 0, "grammar.one", "same"),
            {**second, "relation": "adapted", "change": "major"},
        ],
    }
    assert _check(setup, capsys, json.loads(out)) == (0, out, "")


def test_an_adapted_pair_may_omit_its_change_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    setup = _setup(tmp_path, monkeypatch)
    status, out, _ = _check(
        setup, capsys, _claim(_pair("two", 1, "categorial.second", "adapted"))
    )
    assert status == 0
    second = _pairs(out)[1]
    assert isinstance(second, dict) and second["change"] == "major"


@pytest.mark.parametrize(
    ("second", "problem"),
    [
        (
            _unlabeled("two", 1, "categorial.gone"),
            "categorial 0.1.0 exports no categorial.gone",
        ),
        (
            _unlabeled("absent", 1, "categorial.second"),
            "old 0.1.0 exports no old.absent",
        ),
        (
            _unlabeled("two", 0, "grammar.shape"),
            "old.two is a computation and grammar.shape is a family",
        ),
        (
            {**_pair("two", 0, "grammar.shape", "adapted"), "change": "major"},
            "provenance-kind-change",
        ),
        (
            {**_pair("two", 1, "categorial.second", "adapted"), "change": "minor"},
            "records change minor; the interface diff makes it major",
        ),
        (
            {**_unlabeled("two", 1, "categorial.second"), "change": "minor"},
            "records change minor; the interface diff makes it major",
        ),
        (
            _pair("two", 1, "categorial.second", "renamed"),
            "is recorded renamed; its endpoints make it adapted",
        ),
    ],
)
def test_a_false_pair_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    second: JsonObject,
    problem: str,
) -> None:
    setup = _setup(tmp_path, monkeypatch)
    status, out, err = _check(setup, capsys, _claim(second))
    assert (status, out) == (1, "")
    assert problem in err


def test_a_claim_of_another_release_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plan leaves such a claim out, so checking it would check nothing."""
    setup = _setup(tmp_path, monkeypatch)
    claim = {**_split(), "release": "0.2.0"}
    status, out, err = _check(setup, capsys, claim)
    assert (status, out) == (1, "")
    assert "declares release 0.2.0, and the repository's release is 0.1.0" in err


def test_an_unpublished_source_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    setup = _setup(tmp_path, monkeypatch)
    del setup.other.records[COLLECTION, "before.old:0.1.0"]
    status, _, err = _check(
        setup, capsys, _claim(_unlabeled("two", 1, "categorial.second"))
    )
    assert status == 1
    assert "before.old:0.1.0" in err


def test_a_workspace_claim_is_checked_with_its_witness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two files are checked together and printed in the order given."""
    setup = _setup(tmp_path, monkeypatch)
    split = _claim(
        {**_pair("two", 1, "categorial.second", "adapted"), "change": "major"}
    )
    status, out, err = _check(setup, capsys, _factor(), split)
    assert (status, err) == (0, "")
    first, end = json.JSONDecoder().raw_decode(out)
    assert first == _factor()
    assert json.loads(out[end:])["name"] == "split"
    status, _, err = _check(setup, capsys, _factor())
    assert status == 1
    assert "'split' does not name an active package claim" in err


def test_the_plan_requires_the_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A release records no value that its author did not state."""
    claim = _claim(_unlabeled("two", 1, "categorial.second"))
    setup = Scenario(tmp_path, monkeypatch, (claim,))
    setup.publish_source()
    with pytest.raises(ValueError, match="invalid relation None"):
        setup.plan()
    assert not setup.writes


@pytest.mark.parametrize(
    "arguments", [["provenance-check"], ["layout", "review/split.json"]]
)
def test_files_are_given_to_this_mode_alone(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ci", *arguments]) == 2
    assert "required by provenance-check only" in capsys.readouterr().err
