"""``qvr build`` reports a rejected module as a located diagnostic."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli import main

from tests.packages._support import (
    bare_clone,
    commit_all,
    isolate_git,
    package_manifest,
    write_package,
)

UNARY = """export define scale(x : Real) : Real !{} =
    return x
"""

BINARY_CALL = """import unary.lib as U

define main() : Real !{} =
    let y <- U.scale(1.0, 2.0)
    return y
"""


def test_an_arity_mismatch_across_a_package_import_is_a_located_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    isolate_git(monkeypatch, tmp_path)
    working = tmp_path / "unary-src"
    write_package(
        working,
        package_manifest("unary", "1.0.0", modules=("unary.lib",)),
        {"unary.lib": UNARY},
    )
    commit_all(working, "unary 1.0.0", tag="v1.0.0")
    url = bare_clone(working, tmp_path / "unary.git")
    root = write_package(
        tmp_path / "caller",
        package_manifest(
            "caller", "0.1.0", f'unary = {{ git = "{url}", rev = "v1.0.0" }}\n'
        ),
        {"caller.lib": BINARY_CALL.replace("scale(1.0, 2.0)", "scale(1.0)")},
    )
    monkeypatch.chdir(root)
    assert main(["lock"]) == 0
    assert main(["fetch"]) == 0
    (root / "caller" / "lib.qvr").write_text(BINARY_CALL, encoding="utf-8")
    capsys.readouterr()
    assert main(["build", "--offline"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("qvr: ")
    assert "Traceback" not in err
    assert "caller/lib.qvr:4" in err
    assert "[qiec-call-arity]" in err
