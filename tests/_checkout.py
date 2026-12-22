"""Use the checkout inventory captured at packaging time on Emscripten."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def checkout_files(root: Path, path: str, *, untracked: bool = False) -> list[str]:
    """Return Git's paths, including untracked nonignored files when requested."""
    if sys.platform == "emscripten":
        import json

        inventory = json.loads((root / "checkout.json").read_bytes())
        return inventory["including_untracked" if untracked else "tracked"][path]
    options = ["--cached", "--others", "--exclude-standard"] if untracked else []
    listed = subprocess.run(
        ["git", "ls-files", "-z", *options, "--", path],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [name for name in listed.split("\0") if name]
