"""Explicit example markers extend the tutorial execution contract to all docs."""

import re
import subprocess
import sys
from pathlib import Path

from tests import test_doc_blocks as examples


def _track(root: Path) -> None:
    """Make ``root`` a git work tree that tracks every file now in it.

    Parameters
    ----------
    root : Path
        The directory.
    """
    if sys.platform == "emscripten":
        from tests.packages._browser import fixture_git

        fixture_git(root, ["init"])
        fixture_git(root, ["add", "--all"])
        return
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
    """An untracked sidecar or draft under a doc root is not collected.

    Parameters
    ----------
    tmp_path : Path
        The test's directory.
    monkeypatch : pytest.MonkeyPatch
        Points the collector at the test's repository.
    """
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


def test_a_page_runs_its_python_blocks_in_order_in_one_namespace():
    """A block reads what earlier blocks define; a failure starts afresh."""
    assert (
        examples.run_python_page("page.md", [(0, "x = 1"), (1, "assert x == 1")]) == []
    )
    failures = examples.run_python_page(
        "page.md", [(0, "x = 1"), (1, "raise ValueError('boom')"), (2, "y = x")]
    )
    # after a failure the rest run in a fresh namespace
    assert [failure.splitlines()[0] for failure in failures] == [
        "page.md:pyblk1",
        "page.md:pyblk2",
    ]
    assert "ValueError: boom" in failures[0]
    assert "NameError" in failures[1]


def test_a_page_whose_blocks_build_on_each_other_passes_on_two_workers(tmp_path):
    """A page's blocks are one test, so two workers cannot split them."""
    # model-refits.md's later blocks read names its earlier blocks define
    page = "docs/guides/model-refits.md"
    assert len(examples._PY_PAGES[page]) > 1
    if sys.platform == "emscripten":
        from tests._browser_verification import run_job
        from tools.verification import Suite

        target = f"tests/test_doc_blocks.py::test_python_doc_page[{page}]"
        job = Suite.load().owner(target, frozenset())
        done = run_job(job, 2, tmp_path, target)
    else:
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "-n",
                "2",
                str(Path(examples.__file__)),
                "-k",
                "test_python_doc_page and model-refits",
            ],
            cwd=examples._REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "1 passed" in done.stdout
