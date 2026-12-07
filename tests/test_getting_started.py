"""The quickstart's package works end to end, as its page shows it.

The page ``docs/getting-started/quickstart.md`` builds a package: a manifest
(its ``toml`` block), a data file (its ``json`` block), and two modules (its
``<!-- compile: file PATH -->`` blocks, which the documentation gate checks
as the files of one package). These tests write exactly those blocks to a
fresh directory and run every command the page runs, through ``qvr``'s own
entry point: ``check``, ``lock``, ``test``, ``experiment lock``, and
``experiment run --locked`` twice. The second run reads the stored record. Each output the page shows is compared with the
command's output, and the fitted posterior with the exact conjugate
posterior that the module's test states.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.dsl.literate.blocks import scan_blocks

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PAGE = _REPO_ROOT / "docs" / "getting-started" / "quickstart.md"
_FENCE = re.compile(r"^```([a-z]*)\n(.*?)^```", re.M | re.S)
_SUMMARY = re.compile(r"^    p: mean (\d\.\d{4}) sd (\d\.\d{4})$", re.M)
_SHORT_HASH = re.compile(r"[0-9a-f]{12}…")

_EXACT_MEAN = 9 / 14
"""The mean of the Beta(9, 5) posterior after seven heads in ten flips."""

_EXACT_SD = math.sqrt(9 * 5 / (14**2 * 15))
"""The standard deviation of the Beta(9, 5) posterior."""

_MEAN_TOLERANCE = 0.03
"""How far a fitted posterior mean may lie from the exact one: about five
Monte Carlo standard errors of 1000 draws of two chains."""

_SD_TOLERANCE = 0.02
"""How far a fitted posterior standard deviation may lie from the exact one."""


def _page() -> str:
    return _PAGE.read_text("utf-8")


def _package_files() -> dict[str, str]:
    """The files of the page's package, each the body of the block that is it."""
    text = _page()
    files = {
        block.path: block.body
        for block in scan_blocks(text, literate=False)
        if block.mode == "file"
    }
    by_language: dict[str, list[str]] = {}
    for match in _FENCE.finditer(text):
        by_language.setdefault(match.group(1), []).append(match.group(2))
    (manifest,) = by_language["toml"]
    (data,) = by_language["json"]
    files["qvr.toml"] = manifest
    files["coins/flips.json"] = data
    return files


def _following(marker: str) -> str:
    """The body of the first fenced block after a passage of the page."""
    text = _page()
    match = _FENCE.search(text, text.index(marker) + len(marker))
    assert match is not None, marker
    return match.group(2)


def _qvr(
    args: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str]:
    monkeypatch.setattr(sys, "argv", ["qvr", *args])
    status = main()
    captured = capsys.readouterr()
    return status, captured.out + captured.err


def test_the_page_states_a_package_of_two_modules() -> None:
    assert sorted(_package_files()) == [
        "coins/flips.json",
        "coins/model.qvr",
        "coins/prior.qvr",
        "qvr.toml",
    ]
    layout = _following("The package is a directory with this layout:")
    listed = [line.strip() for line in layout.splitlines()]
    assert listed == ["qvr.toml", "coins/", "prior.qvr", "model.qvr", "flips.json"]


def test_the_package_checks_locks_tests_and_fits_as_the_page_shows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "coins-package"
    for name, body in _package_files().items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(body, "utf-8")
    monkeypatch.chdir(root)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    status, out = _qvr(["check", "coins/model.qvr"], monkeypatch, capsys)
    assert status == 0, out
    assert out == _following("qvr check coins/model.qvr\n```\n")

    status, out = _qvr(["lock"], monkeypatch, capsys)
    assert status == 0, out
    assert (root / "qvr.lock").is_file()

    status, out = _qvr(["test", "."], monkeypatch, capsys)
    assert status == 0, out
    assert out == _following("qvr test .\n```\n")

    target = "coins/model.qvr:posterior"
    status, unlocked_hash = _qvr(["experiment", "hash", target], monkeypatch, capsys)
    assert status == 0, unlocked_hash
    status, out = _qvr(["experiment", "hash", target, "--locked"], monkeypatch, capsys)
    assert status != 0
    assert "flips.json is not pinned" in out

    status, out = _qvr(["experiment", "lock", target], monkeypatch, capsys)
    assert status == 0, out
    assert (root / "qvr.experiments.lock").is_file()
    status, locked_hash = _qvr(
        ["experiment", "hash", target, "--locked"], monkeypatch, capsys
    )
    assert status == 0, locked_hash
    assert locked_hash == unlocked_hash

    run = ["experiment", "run", target, "--locked"]
    status, out = _qvr(run, monkeypatch, capsys)
    assert status == 0, out
    shown = _following("qvr experiment run coins/model.qvr:posterior --locked\n```\n")
    assert _shortened(out) == _shortened(shown)
    (fitted,) = _SUMMARY.findall(out)
    (displayed,) = _SUMMARY.findall(shown)
    for mean, sd in (fitted, displayed):
        assert abs(float(mean) - _EXACT_MEAN) < _MEAN_TOLERANCE
        assert abs(float(sd) - _EXACT_SD) < _SD_TOLERANCE

    status, again = _qvr(run, monkeypatch, capsys)
    assert status == 0, again
    assert again == out.replace(": computed", ": stored")
    assert _shortened(again) == _shortened(
        _following(
            "Run the same command again to read the stored record from `.qvr/cache`."
        )
    )


def _shortened(output: str) -> str:
    """An output with its hashes and its fitted summary abstracted.

    A hash changes with the core's serialization, and a fitted summary with
    the sampler's floating-point arithmetic, so the page's text is compared
    with a run's in every other respect; the summaries are compared within
    a Monte Carlo tolerance above.
    """
    hashes = re.sub(r"\b[0-9a-f]{12}(?:…|[0-9a-f]{52}\b)", "<hash>", output)
    return _SUMMARY.sub("    p: <summary>", hashes)


def test_the_page_shortens_every_hash_it_shows() -> None:
    computed = _following(
        "qvr experiment run coins/model.qvr:posterior --locked\n```\n"
    )
    stored = _following(
        "Run the same command again to read the stored record from `.qvr/cache`."
    )
    assert len(_SHORT_HASH.findall(computed)) == 3, computed
    assert _SHORT_HASH.findall(stored) == _SHORT_HASH.findall(computed)
