"""Explicit example markers extend the tutorial execution contract to all docs."""

import re
import subprocess
from pathlib import Path

from tests import test_doc_blocks as examples


def _track(root: Path) -> None:
    """Make ``root`` a git work tree that tracks every file now in it.

    Parameters
    ----------
    root : Path
        The directory.
    """
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)


def test_qvr_collection_checks_gallery_source_includes(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    gallery = docs / "examples"
    gallery.mkdir(parents=True)
    source = "define one() : Int !{} =\n    return 1\n"
    (gallery / "one.qvr").write_text(source)
    (gallery / "one.md").write_text(
        '<!-- compile: qiec -->\n```qvr\n--8<-- "docs/examples/one.qvr"\n```\n'
    )
    _track(tmp_path)
    monkeypatch.setattr(examples, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(examples, "_DOC_ROOTS", (docs,))
    assert examples._collect_qvr_blocks() == [
        ("docs/examples/one.md", 0, "qiec", source)
    ]


def test_gallery_articles_show_qvr_before_the_walkthrough():
    gallery = examples._REPO_ROOT / "docs" / "examples"
    headings = (
        "Overview",
        "QVR source",
        "Understanding the model",
        "Walkthrough",
        "Try it",
    )
    for path in sorted(gallery.glob("*.md")):
        if path.name in {"index.md", "README.md"}:
            continue
        text = path.read_text()
        sections = list(re.finditer(r"^## ([^\n]+)$", text, re.M))
        assert tuple(match[1] for match in sections[:5]) == headings, path.name
        source = text[sections[1].end() : sections[2].start()]
        assert examples._QVR_FENCE_RE.search(source), path.name


def test_python_collection_respects_page_defaults_and_explicit_markers(
    tmp_path, monkeypatch
):
    root = tmp_path / "repo"
    docs = root / "docs"
    tutorial = docs / "tutorials" / "chapter.md"
    api = docs / "api" / "binding.md"
    guide = docs / "guides" / "binding.md"
    readme = root / "README.md"
    for path in (tutorial, api, guide, readme):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "```python\nimplicit = 1\n```\n\n"
            "<!-- python: skip -->\n```python\nskipped = 2\n```\n\n"
            "<!-- python: run -->\n```python\nexplicit = 3\n```\n\n"
            "<!-- python: run -->\n```python\nassert explicit == 3\n```\n"
        )
    _track(root)
    monkeypatch.setattr(examples, "_REPO_ROOT", root)
    monkeypatch.setattr(examples, "_DOC_ROOTS", (docs, readme))
    monkeypatch.setattr(examples, "_TUTORIAL_ROOT", tutorial.parent)
    collected = examples._collect_py_blocks()
    for path in (api, guide, readme, tutorial):
        blocks = [
            (index, body.strip())
            for name, index, _, body in collected
            if name == str(path.relative_to(root))
        ]
        assert blocks == ([(0, "implicit = 1")] if path == tutorial else []) + [
            (2, "explicit = 3"),
            (3, "assert explicit == 3"),
        ]


def test_a_file_the_repository_does_not_track_is_not_a_doc(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    page = docs / "page.md"
    page.write_text(
        "<!-- compile: qiec -->\n```qvr\ndefine one() : Int !{} =\n    return 1\n```\n"
    )
    _track(tmp_path)
    # a sidecar the operating system writes beside the page, and a draft
    (docs / "._page.md").write_bytes(b"\x00\x05\x16\x07\xb0 not utf-8 \xff")
    (docs / "draft.md").write_text("```qvr\nnot qvr at all\n```\n")
    monkeypatch.setattr(examples, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(examples, "_DOC_ROOTS", (docs,))
    assert examples._iter_md_files() == [page]
    assert [name for name, *_ in examples._collect_qvr_blocks()] == ["docs/page.md"]
