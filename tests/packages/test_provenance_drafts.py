"""Completing a derivation draft whose symbols are written by release and path."""

from __future__ import annotations

import pytest

from quivers.packages.atrepo import JsonObject
from quivers.packages.interface import InterfaceSymbol
from quivers.packages.provenance import module_of
from quivers.packages.provenance_sources import (
    DraftError,
    complete_draft,
    draft_releases,
    unaccounted_section,
)

SOURCE = "at://did:plc:alice/dev.quivers.package.version/models:0.1.0"
TARGET = "at://did:plc:bob/dev.quivers.package.version/core:0.1.0"


def _symbol(path: str, kind: str, identity: str) -> InterfaceSymbol:
    return InterfaceSymbol(
        path=path,
        kind=kind,
        module=module_of(path, kind),
        identity=identity,
        body=identity + "-body",
        type="t",
    )


INTERFACES = {
    SOURCE: (
        _symbol("models.core.keep", "computation", "K"),
        _symbol("models.core.Dir", "family", "D"),
        _symbol("models.core.Dir", "constructor", "C"),
    ),
    TARGET: (_symbol("core.main.keep", "computation", "K"),),
}


def _draft(source: JsonObject, target: JsonObject, **extra: JsonObject) -> JsonObject:
    return {
        "$type": "dev.quivers.package.derivation",
        "sources": [
            {"ref": {"uri": SOURCE, "cid": "c1"}, "name": "models", "version": "0.1.0"}
        ],
        "targets": [
            {"ref": {"uri": TARGET, "cid": "c2"}, "name": "core", "version": "0.1.0"}
        ],
        "pairs": [{"source": source, "target": target, "relation": "same"}],
        "createdAt": "2026-12-15T00:00:00Z",
        **extra,
    }


def test_symbols_by_path_are_read_from_the_release() -> None:
    draft = _draft(
        {"release": 0, "path": "models.core.keep"},
        {"release": 0, "path": "core.main.keep"},
        unaccounted={"sources": [], "targets": []},
    )
    assert draft_releases(draft) == (SOURCE, TARGET)
    record = complete_draft(draft, INTERFACES)
    assert "unaccounted" not in record
    assert record["pairs"] == [
        {
            "source": {
                "release": 0,
                "path": "models.core.keep",
                "kind": "computation",
                "identity": "K",
                "body": "K-body",
            },
            "target": {
                "release": 0,
                "path": "core.main.keep",
                "kind": "computation",
                "identity": "K",
                "body": "K-body",
            },
            "relation": "same",
        }
    ]


def test_a_shared_path_needs_its_kind() -> None:
    target: JsonObject = {"release": 0, "path": "core.main.keep"}
    with pytest.raises(DraftError) as refused:
        complete_draft(
            _draft({"release": 0, "path": "models.core.Dir"}, target), INTERFACES
        )
    assert refused.value.code == "provenance-draft-ambiguous-path"
    assert "constructor, family" in refused.value.message
    record = complete_draft(
        _draft({"release": 0, "path": "models.core.Dir", "kind": "family"}, target),
        INTERFACES,
    )
    pairs = record["pairs"]
    assert isinstance(pairs, list) and isinstance(pairs[0], dict)
    assert pairs[0]["source"] == {
        "release": 0,
        "path": "models.core.Dir",
        "kind": "family",
        "identity": "D",
        "body": "D-body",
    }


@pytest.mark.parametrize(
    ("source", "code"),
    [
        ({"release": 0, "path": "models.core.gone"}, "provenance-draft-unknown-path"),
        ({"release": 3, "path": "models.core.keep"}, "provenance-draft-unknown-path"),
        (
            {"release": 0, "path": "models.core.keep", "kind": "family"},
            "provenance-draft-unknown-path",
        ),
        ({"path": "models.core.keep"}, "provenance-malformed"),
    ],
)
def test_refusals(source: JsonObject, code: str) -> None:
    with pytest.raises(DraftError) as refused:
        complete_draft(
            _draft(source, {"release": 0, "path": "core.main.keep"}), INTERFACES
        )
    assert refused.value.code == code


def test_a_symbol_written_in_full_is_kept_for_the_checks() -> None:
    written: JsonObject = {
        "release": 0,
        "path": "models.core.nothing",
        "kind": "computation",
        "identity": "X",
        "body": "X",
    }
    record = complete_draft(
        _draft(written, {"release": 0, "path": "core.main.keep"}), INTERFACES
    )
    pairs = record["pairs"]
    assert isinstance(pairs, list) and isinstance(pairs[0], dict)
    assert pairs[0]["source"] == written


def test_a_listed_unaccounted_symbol_refuses() -> None:
    section = unaccounted_section(
        [("models 0.1.0", INTERFACES[SOURCE])],
        [("core 0.1.0", INTERFACES[TARGET])],
        [(0, "models.core.keep", 0, "core.main.keep")],
    )
    assert section == {
        "sources": [
            {"release": 0, "name": "models 0.1.0", "paths": ["models.core.Dir"]}
        ],
        "targets": [{"release": 0, "name": "core 0.1.0", "paths": []}],
    }
    draft = _draft(
        {"release": 0, "path": "models.core.keep"},
        {"release": 0, "path": "core.main.keep"},
        unaccounted=section,
    )
    with pytest.raises(DraftError) as refused:
        complete_draft(draft, INTERFACES)
    assert refused.value.code == "provenance-draft-unaccounted"
    assert refused.value.message.endswith("models 0.1.0: models.core.Dir")
