"""The lexicon tree: placement, record validation, and schema evolution.

Each lexicon lives at the path its NSID names. Records are validated by
panproto plus the checks `tests.packages._lexicons` adds where panproto's
atproto validation is silent; `test_each_constraint_kind_is_enforced` proves,
per kind of constraint a Quivers lexicon states, that a record violating it is
rejected. The evolution tests mutate copies of the published lexicons and
require each forbidden change to be refused by the rules the publication tool
and CI apply.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from pathlib import Path

import panproto
import pytest

from quivers.packages.atrepo import JsonObject, JsonValue
from tests.packages._lexicons import (
    LEXICONS,
    content_cid,
    lexicon,
    lexicon_path,
    nsids,
    record_problems,
)
from tools.lexicons.evolution import (
    evolution_problems,
    evolution_report,
    read_tree,
    tree_at,
)

REPOSITORY = Path(__file__).resolve().parents[2]

CID = content_cid({"record": 1})
OTHER_CID = content_cid({"record": 2})
DID = "did:plc:f5ikyd5ukm7tugfwrqb5mbpq"
VERSION_URI = f"at://{DID}/dev.quivers.package.version/worlds:1.0.0"
PACKAGE_URI = f"at://{DID}/dev.quivers.package.package/worlds"
NOW = "2026-12-16T12:00:00Z"


def _ref(uri: str = VERSION_URI, cid: str = CID) -> JsonObject:
    return {"uri": uri, "cid": cid}


def _symbol(release: int = 0, path: str = "worlds.boolean.weight") -> JsonObject:
    return {
        "release": release,
        "path": path,
        "kind": "computation",
        "identity": "a" * 64,
        "body": "a" * 64,
    }


def _release() -> JsonObject:
    return {
        "ref": _ref(),
        "name": "worlds",
        "version": "1.0.0",
        "exports": {"count": 3, "digest": "b" * 64},
    }


def _version() -> JsonObject:
    return {
        "$type": "dev.quivers.package.version",
        "package": _ref(PACKAGE_URI),
        "name": "worlds",
        "version": "1.0.0",
        "git": "https://example.org/worlds.git",
        "commit": "0" * 40,
        "dependencies": [
            {
                "package": PACKAGE_URI.replace("worlds", "logic"),
                "name": "logic",
                "minimum": "1.0.0",
            }
        ],
        "modules": [
            {"path": "worlds.boolean", "core": "c" * 64, "interface": "d" * 64}
        ],
        "data": [
            {
                "name": "reading",
                "source": "layers",
                "location": "data/reading",
                "blake3": "e" * 64,
                "uri": "at://did:web:example.org/pub.layers.corpus.corpus/reading",
                "revision": "f" * 40,
                "schema": "5c4e",
                "records": 10,
            }
        ],
        "workspaces": [
            {
                "workspace": f"at://{DID}/dev.quivers.workspace.workspace/grammars",
                "name": "grammars",
                "minimum": "0.1.0",
            }
        ],
        "createdAt": NOW,
    }


def _derivation() -> JsonObject:
    return {
        "$type": "dev.quivers.package.derivation",
        "sources": [_release()],
        "targets": [_release()],
        "pairs": [
            {
                "source": _symbol(),
                "target": _symbol(),
                "relation": "adapted",
                "change": "major",
                "note": "a note",
            }
        ],
        "dropped": [
            {
                "symbol": _symbol(path="worlds.boolean.bias"),
                "reason": "replaced",
                "supersededBy": [_symbol(path="worlds.boolean.offset")],
            }
        ],
        "complete": [0],
        "fileSources": [
            {
                "git": "https://example.org/worlds.git",
                "commit": "1" * 40,
                "path": "scripts/fit.py",
                "blob": "2" * 40,
                "anchor": "fitted_kernel",
            }
        ],
        "fromFiles": [{"file": 0, "target": _symbol(path="worlds.boolean.kernel")}],
        "createdAt": NOW,
    }


def _succession() -> JsonObject:
    return {
        "$type": "dev.quivers.package.succession",
        "predecessor": _ref(PACKAGE_URI),
        "successor": _ref(PACKAGE_URI.replace(DID, "did:plc:other"), OTHER_CID),
        "carried": [{"release": _ref(), "republished": _ref(cid=OTHER_CID)}],
        "createdAt": NOW,
    }


def _attestation() -> JsonObject:
    return {
        "$type": "dev.quivers.index.attestation",
        "subject": _ref(),
        "verdict": "attests",
        "standsFor": ["did:plc:34mbm5v3umztwvvgnttvcz6e"],
        "checks": ["records", "content"],
        "checker": "0.90.0",
        "reason": "account-lost",
        "createdAt": NOW,
    }


def _metadata() -> JsonObject:
    return {
        "$type": "dev.quivers.package.metadata",
        "package": PACKAGE_URI,
        "description": "Possible worlds.",
        "source": "https://github.com/quivers-dev/grammars",
        "tags": [{"label": "semantics", "uri": "https://example.org/semantics"}],
    }


def _workspace_derivation() -> JsonObject:
    return {
        "$type": "dev.quivers.workspace.derivation",
        "kind": "factored",
        "sources": [_ref()],
        "target": _ref(cid=OTHER_CID),
        "witnesses": [_ref()],
        "members": [{"source": _ref(), "target": _ref(), "via": "lineage"}],
        "new": [_ref()],
        "createdAt": NOW,
    }


VALID: dict[str, Callable[[], JsonObject]] = {
    "dev.quivers.package.version": _version,
    "dev.quivers.package.derivation": _derivation,
    "dev.quivers.package.succession": _succession,
    "dev.quivers.index.attestation": _attestation,
    "dev.quivers.package.metadata": _metadata,
    "dev.quivers.workspace.derivation": _workspace_derivation,
    "dev.quivers.provenance.endorsement": lambda: {
        "$type": "dev.quivers.provenance.endorsement",
        "subject": _ref(),
        "note": "agreed",
        "createdAt": NOW,
    },
    "dev.quivers.provenance.revocation": lambda: {
        "$type": "dev.quivers.provenance.revocation",
        "subject": _ref(),
        "reason": "superseded by a corrected claim",
        "createdAt": NOW,
    },
}


_NSID_LITERAL = re.compile(
    r"""["'](dev\.quivers\.[a-z]+\.[A-Za-z]+)(?:#[A-Za-z]+)?["']"""
)


def _named_nsids() -> set[str]:
    sources = [
        *(REPOSITORY / "src" / "quivers" / "packages").glob("*.py"),
        *(REPOSITORY / "tools" / "package-index").glob("*.js"),
    ]
    found: set[str] = set()
    for path in sources:
        found.update(_NSID_LITERAL.findall(path.read_text(encoding="utf-8")))
    return found


def test_every_lexicon_lives_at_its_nsid() -> None:
    names = nsids()
    assert names, "the lexicon tree is empty"
    for nsid in names:
        assert lexicon_path(nsid).is_file()
        assert lexicon(nsid)["lexicon"] == 1
    named = _named_nsids()
    assert "dev.quivers.package.version" in named
    assert "dev.quivers.provenance.endorsement" in named
    assert named <= set(names), sorted(named - set(names))


def test_a_misplaced_lexicon_is_refused(tmp_path: Path) -> None:
    misplaced = tmp_path / "dev" / "quivers" / "package" / "versions.json"
    misplaced.parent.mkdir(parents=True)
    misplaced.write_text(json.dumps(lexicon("dev.quivers.package.version")))
    with pytest.raises(
        ValueError, match="must declare the id dev.quivers.package.versions"
    ):
        read_tree(tmp_path)


def test_the_wheel_ships_no_lexicons() -> None:
    assert not (REPOSITORY / "src" / "quivers" / "packages" / "lexicons").exists()
    assert LEXICONS == REPOSITORY / "lexicons"


@pytest.mark.parametrize("nsid", sorted(VALID))
def test_valid_records_pass(nsid: str) -> None:
    assert record_problems(nsid, VALID[nsid]()) == ()


def _set(path: tuple[str | int, ...], value: JsonValue) -> Callable[[JsonObject], None]:
    def mutate(record: JsonObject) -> None:
        node: JsonValue = record
        for key in path[:-1]:
            node = node[key]  # type: ignore[index]
        node[path[-1]] = value  # type: ignore[index]

    return mutate


def _delete(path: tuple[str | int, ...]) -> Callable[[JsonObject], None]:
    def mutate(record: JsonObject) -> None:
        node: JsonValue = record
        for key in path[:-1]:
            node = node[key]  # type: ignore[index]
        del node[path[-1]]  # type: ignore[arg-type]

    return mutate


_MUTATIONS: dict[str, tuple[str, Callable[[JsonObject], None]]] = {
    "required property": ("dev.quivers.package.version", _delete(("commit",))),
    "required property of a nested object": (
        "dev.quivers.package.version",
        _delete(("dependencies", 0, "minimum")),
    ),
    "required property of a cross-document definition": (
        "dev.quivers.package.derivation",
        _delete(("pairs", 0, "source", "identity")),
    ),
    "undeclared property": ("dev.quivers.package.version", _set(("homepage",), "x")),
    "undeclared nested property": (
        "dev.quivers.package.derivation",
        _set(("sources", 0, "label"), "x"),
    ),
    "string maxLength": ("dev.quivers.package.version", _set(("name",), "w" * 257)),
    "string minLength": (
        "dev.quivers.package.metadata",
        _set(("tags", 0, "label"), ""),
    ),
    "string maxGraphemes": (
        "dev.quivers.package.derivation",
        _set(("pairs", 0, "note"), "é" * 257),
    ),
    "integer minimum": ("dev.quivers.package.derivation", _set(("complete", 0), -1)),
    "integer minimum in a nested definition": (
        "dev.quivers.package.derivation",
        _set(("pairs", 0, "target", "release"), -1),
    ),
    "integer type (a string)": (
        "dev.quivers.package.version",
        _set(("data", 0, "records"), "10"),
    ),
    "integer type (a float)": (
        "dev.quivers.package.derivation",
        _set(("fromFiles", 0, "file"), 0.5),
    ),
    "integer type (a boolean)": (
        "dev.quivers.package.derivation",
        _set(("sources", 0, "exports", "count"), True),
    ),
    "string type": ("dev.quivers.package.version", _set(("quivers",), 3)),
    "string type of an open enumeration": (
        "dev.quivers.index.attestation",
        _set(("verdict",), ["attests"]),
    ),
    "format datetime": (
        "dev.quivers.package.succession",
        _set(("createdAt",), "today"),
    ),
    "format at-uri": (
        "dev.quivers.package.version",
        _set(("dependencies", 0, "package"), "worlds"),
    ),
    "format uri": (
        "dev.quivers.package.version",
        _set(("documentation",), "not a url"),
    ),
    "format did": ("dev.quivers.index.attestation", _set(("standsFor", 0), "alice")),
    "strong reference cid format": (
        "dev.quivers.provenance.endorsement",
        _set(("subject", "cid"), "bafy-not-a-cid"),
    ),
    "strong reference missing cid": (
        "dev.quivers.provenance.revocation",
        _delete(("subject", "cid")),
    ),
    "strong reference not an object": (
        "dev.quivers.package.succession",
        _set(("predecessor",), PACKAGE_URI),
    ),
    "array type": ("dev.quivers.package.version", _set(("modules",), "worlds.boolean")),
    "array maxLength": (
        "dev.quivers.package.metadata",
        _set(("tags",), [{"label": f"t{index}"} for index in range(13)]),
    ),
    "array minLength": ("dev.quivers.package.succession", _set(("carried",), [])),
    "array minLength of a workspace claim": (
        "dev.quivers.workspace.derivation",
        _set(("sources",), []),
    ),
    "object type": ("dev.quivers.package.derivation", _set(("pairs", 0), "same")),
    "fixed-length string": (
        "dev.quivers.package.derivation",
        _set(("fileSources", 0, "commit"), "1" * 39),
    ),
    "$type of another collection": (
        "dev.quivers.provenance.endorsement",
        _set(("$type",), "dev.quivers.provenance.revocation"),
    ),
}


@pytest.mark.parametrize("kind", sorted(_MUTATIONS))
def test_each_constraint_kind_is_enforced(kind: str) -> None:
    nsid, mutate = _MUTATIONS[kind]
    record = VALID[nsid]()
    assert record_problems(nsid, record) == ()
    mutate(record)
    assert record_problems(nsid, record), f"{kind}: a violating record was accepted"


def test_boolean_type_is_enforced() -> None:
    record: JsonObject = {
        "$type": "dev.quivers.package.yank",
        "version": _ref(),
        "yanked": True,
        "createdAt": NOW,
    }
    assert record_problems("dev.quivers.package.yank", record) == ()
    record["yanked"] = "yes"
    assert record_problems("dev.quivers.package.yank", record)


# -- evolution --------------------------------------------------------------


def _version_lexicon() -> dict[str, JsonValue]:
    return copy.deepcopy(lexicon("dev.quivers.package.version"))


def _body(document: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return document["defs"]["main"]["record"]  # type: ignore[index,return-value]


def _make_required(document: dict[str, JsonValue]) -> None:
    _body(document)["required"].append("subdir")  # type: ignore[union-attr]


def _add_required_field(document: dict[str, JsonValue]) -> None:
    _body(document)["properties"]["license"] = {"type": "string"}  # type: ignore[index]
    _body(document)["required"].append("license")  # type: ignore[union-attr]


def _make_optional(document: dict[str, JsonValue]) -> None:
    _body(document)["required"].remove("commit")  # type: ignore[union-attr]


def _remove_field(document: dict[str, JsonValue]) -> None:
    del _body(document)["properties"]["subdir"]  # type: ignore[arg-type]


def _rename_field(document: dict[str, JsonValue]) -> None:
    properties = _body(document)["properties"]
    properties["directory"] = properties.pop("subdir")  # type: ignore[union-attr]


def _change_type(document: dict[str, JsonValue]) -> None:
    _body(document)["properties"]["commit"] = {"type": "integer"}  # type: ignore[index]


def _change_max_length(document: dict[str, JsonValue]) -> None:
    _body(document)["properties"]["name"]["maxLength"] = 512  # type: ignore[index]


def _add_max_length(document: dict[str, JsonValue]) -> None:
    _body(document)["properties"]["quivers"]["maxLength"] = 64  # type: ignore[index]


def _remove_max_length(document: dict[str, JsonValue]) -> None:
    del _body(document)["properties"]["git"]["maxLength"]  # type: ignore[arg-type,index]


def _change_format(document: dict[str, JsonValue]) -> None:
    _body(document)["properties"]["createdAt"]["format"] = "uri"  # type: ignore[index]


def _change_reference(document: dict[str, JsonValue]) -> None:
    _body(document)["properties"]["package"]["ref"] = "#module"  # type: ignore[index]


def _remove_definition(document: dict[str, JsonValue]) -> None:
    del document["defs"]["data"]  # type: ignore[arg-type,index]


def _change_item_type(document: dict[str, JsonValue]) -> None:
    _body(document)["properties"]["modules"]["items"] = {"type": "string"}  # type: ignore[index]


def _change_key(document: dict[str, JsonValue]) -> None:
    document["defs"]["main"]["key"] = "tid"  # type: ignore[index]


def _close_union(document: dict[str, JsonValue]) -> None:
    _body(document)["properties"]["variant"] = {  # type: ignore[index]
        "type": "union",
        "closed": True,
        "refs": ["#module", "#data"],
    }


_BREAKING: dict[str, Callable[[dict[str, JsonValue]], None]] = {
    "a field made required": _make_required,
    "a new required field": _add_required_field,
    "a required field made optional": _make_optional,
    "a field removed": _remove_field,
    "a field renamed": _rename_field,
    "a type changed": _change_type,
    "an item type changed": _change_item_type,
    "maxLength changed": _change_max_length,
    "maxLength added": _add_max_length,
    "maxLength removed": _remove_max_length,
    "a format changed": _change_format,
    "a reference changed": _change_reference,
    "a definition removed": _remove_definition,
    "the record key changed": _change_key,
}


@pytest.mark.parametrize("change", sorted(_BREAKING))
def test_lexicon_changes_follow_the_evolution_rules(change: str) -> None:
    old = _version_lexicon()
    new = _version_lexicon()
    _BREAKING[change](new)
    problems = evolution_problems(old, new)
    assert problems, f"{change} was accepted"
    assert all("declare a new NSID" in problem for problem in problems)


def test_a_closed_union_keeps_its_members() -> None:
    old = _version_lexicon()
    _close_union(old)
    new = copy.deepcopy(old)
    _body(new)["properties"]["variant"]["refs"].append("#dependency")  # type: ignore[index,union-attr]
    assert evolution_problems(old, new)


def test_optional_fields_and_descriptions_may_change() -> None:
    old = _version_lexicon()
    new = _version_lexicon()
    _body(new)["properties"]["license"] = {"type": "string", "maxLength": 64}  # type: ignore[index]
    new["description"] = "Another description."
    _body(new)["properties"]["name"]["description"] = "Changed."  # type: ignore[index]
    data = new["defs"]["data"]["properties"]["source"]  # type: ignore[index]
    data["knownValues"] = ["file", "layers", "url"]  # type: ignore[index]
    new["defs"]["extra"] = {
        "type": "object",
        "required": ["a"],
        "properties": {"a": {"type": "string"}},
    }  # type: ignore[index]
    assert evolution_problems(old, new) == ()


def test_panproto_classifies_the_breaking_mutations() -> None:
    protocol = panproto.get_builtin_protocol("atproto")
    old = _version_lexicon()
    new = _version_lexicon()
    _remove_field(new)
    report = panproto.diff_and_classify(
        panproto.parse_atproto_lexicon(old),
        panproto.parse_atproto_lexicon(new),
        protocol,
    )
    assert not report.compatible


def test_a_removed_lexicon_is_refused() -> None:
    tree = read_tree(LEXICONS)
    baseline = dict(tree)
    baseline["dev.quivers.package.retired"] = {
        "lexicon": 1,
        "id": "dev.quivers.package.retired",
        "defs": {},
    }
    assert evolution_report(baseline, tree) == (
        "dev.quivers.package.retired: the lexicon was removed; a published NSID stays",
    )


def test_the_tree_keeps_the_evolution_rules_against_the_committed_tree() -> None:
    committed = tree_at("HEAD", repository=REPOSITORY)
    assert evolution_report(committed, read_tree(LEXICONS)) == ()
