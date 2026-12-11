"""Generated-asset gates for the QVR QIEC grammar."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import panproto

from quivers import _grammar_manifest as _manifest
from tools.grammar_assets import HistoryEntry, parse_actions, unshipped_store_objects


REPO_ROOT = Path(__file__).resolve().parents[2]
GRAMMAR_ROOT = REPO_ROOT / "grammars/qvr"


def test_packaged_grammar_json_matches_generated_source() -> None:
    generated = GRAMMAR_ROOT / "src/grammar.json"
    packaged = REPO_ROOT / "src/quivers/dsl/_grammar_data/grammar.json"
    assert packaged.read_bytes() == generated.read_bytes()


def test_grammar_js_generates_the_checked_in_grammar_data(tmp_path: Path) -> None:
    for name in ("grammar.js", "tree-sitter.json", "package.json"):
        shutil.copy2(GRAMMAR_ROOT / name, tmp_path / name)
    subprocess.run(
        ["tree-sitter", "generate", "--no-parser"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    for name in ("grammar.json", "node-types.json"):
        generated = (tmp_path / "src" / name).read_bytes()
        assert generated == (GRAMMAR_ROOT / "src" / name).read_bytes(), name
    packaged = REPO_ROOT / "src/quivers/dsl/_grammar_data/grammar.json"
    assert packaged.read_bytes() == (tmp_path / "src/grammar.json").read_bytes()


def test_parse_table_keeps_its_headroom() -> None:
    # tree-sitter refuses a parse-action table above 65535 entries; the
    # ceiling keeps room for future syntax and makes a costly rule visible
    # in the change that adds it (see docs/developer/grammar-assets.md).
    assert parse_actions(GRAMMAR_ROOT / "src/parser.c") <= 35000


def test_highlight_query_is_generated_and_zed_uses_the_same_bytes() -> None:
    generator_path = GRAMMAR_ROOT / "queries/_generate.py"
    spec = importlib.util.spec_from_file_location(
        "qvr_highlight_generator", generator_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    canonical = GRAMMAR_ROOT / "queries/highlights.scm"
    zed = REPO_ROOT / "editors/zed-extension-qvr/languages/qvr/highlights.scm"
    expected = module.render()
    assert canonical.read_text(encoding="utf-8") == expected
    assert zed.read_text(encoding="utf-8") == expected
    assert "(indexed_family_decl name:" in expected
    assert "(effect_decl name:" in expected
    assert "(effect_law_decl name:" in expected
    assert "(scoped_operation_decl name:" in expected
    assert "(handler_decl name:" in expected


def test_head_snapshot_is_current_and_matches_manifest() -> None:
    generated = GRAMMAR_ROOT / "src"
    snapshot = GRAMMAR_ROOT / "vcs/parsers/HEAD/source/src"
    for relative in (
        "grammar.json",
        "node-types.json",
        "parser.c",
        "scanner.c",
        "tree_sitter/alloc.h",
        "tree_sitter/array.h",
        "tree_sitter/parser.h",
    ):
        assert (snapshot / relative).read_bytes() == (generated / relative).read_bytes()
    _manifest.verify_snapshot("HEAD", snapshot)


_OBJECTS = "grammars/qvr/vcs/.panproto/objects"


def _store() -> tuple[Sequence[HistoryEntry], dict[str, str]]:
    """The schema history and every commit pinned in or by it."""
    repository = panproto.Repository.open(str(GRAMMAR_ROOT / "vcs"))
    pins = {
        **{
            f"SCHEMA_COMMITS[{name!r}]": c
            for name, c in _manifest.SCHEMA_COMMITS.items()
        },
        **{f"tag {name}": commit for name, commit in repository.list_tags()},
        **{f"branch {name}": commit for name, commit in repository.list_branches()},
    }
    return repository.log(), pins


def _tracked() -> frozenset[str]:
    """The store objects git tracks."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", _OBJECTS],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return frozenset(path for path in listed.split("\0") if path)


def test_a_clean_checkout_serves_every_pinned_schema_commit() -> None:
    history, pins = _store()
    assert unshipped_store_objects(history, pins, _tracked(), _OBJECTS) == []


def test_an_untracked_object_of_the_history_is_named() -> None:
    history, pins = _store()
    head = history[0]
    for key in ("id", "schema_id"):
        item = str(head[key])
        path = f"{_OBJECTS}/{item[:2]}/{item[2:]}"
        problems = unshipped_store_objects(history, pins, _tracked() - {path}, _OBJECTS)
        assert problems == [
            f"object {item[:12]} of the schema history is not tracked by git: {path}"
        ]


def test_a_pin_outside_the_history_is_named() -> None:
    history, pins = _store()
    stray = "0" * 64
    problems = unshipped_store_objects(
        history, {**pins, "SCHEMA_COMMITS['v9.9.9']": stray}, _tracked(), _OBJECTS
    )
    assert problems == [
        "SCHEMA_COMMITS['v9.9.9'] pins 000000000000, which is not in the schema history"
    ]
