"""Use the checkout inventory captured at packaging time on Emscripten."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
from pathlib import Path
import json
import subprocess
import sys


def distribution_records() -> dict[str, dict[str, list[str]]]:
    """Capture requirements and import roots from the native CI environment.

    The browser installs some extensions directly from source. Keep the
    reference wheel inventory outside its import path so the import probe
    cannot accidentally load a native package or see its metadata.
    """
    from importlib import metadata

    records = {}
    for distribution in metadata.distributions():
        name = distribution.metadata["Name"]
        if name and name not in records:
            records[name] = {
                "requires": list(distribution.requires or ()),
                "roots": sorted({path.parts[0] for path in distribution.files or ()}),
            }
    return records


def checkout_files(root: Path, path: str, *, untracked: bool = False) -> list[str]:
    """Return Git's paths, including untracked nonignored files when requested."""
    if sys.platform == "emscripten":
        if (root / ".git").is_dir() and not untracked:
            from dulwich.repo import Repo

            with Repo(root) as repo:
                return sorted(
                    name
                    for key in repo.open_index()
                    if (name := key.decode(errors="surrogateescape")) == path
                    or name.startswith(path + "/")
                    or path == "."
                )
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


def link_head(root: Path, paths: Sequence[str], target: Path) -> None:
    """Export Git's HEAD in the offline suite using verified mounted files."""
    blobs = json.loads((root / "checkout.json").read_bytes())["HEAD"]
    for path in paths:
        names = [name for name in blobs if name == path or name.startswith(path + "/")]
        if not names:
            raise FileNotFoundError(f"No bundled HEAD path {path}")
        for name in names:
            source = (root / name).resolve(strict=True)
            # Match Git's blob object format without buffering the largest
            # generated parser sources in a second copy of WASM memory.
            digest = hashlib.sha1(
                f"blob {source.stat().st_size}\0".encode(), usedforsecurity=False
            )
            with source.open("rb") as stream:
                hashlib.file_digest(stream, lambda: digest)
            if digest.hexdigest() != blobs[name]:
                raise ValueError(f"Bundled source differs from HEAD: {name}")
            exported = target / name
            exported.parent.mkdir(parents=True, exist_ok=True)
            exported.symlink_to(source)


def release_blobs(root: Path, release: str) -> tuple[list[str], bytes]:
    """Capture Git's original filenames and batch stream for offline source checks."""
    if sys.platform == "emscripten":
        source = root / "releases" / release
        return json.loads((source / "names.json").read_bytes()), (
            source / "objects"
        ).read_bytes()
    names = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", release],
        cwd=root,
        capture_output=True,
        check=True,
        text=True,
    ).stdout.splitlines()
    wanted = [
        name
        for name in names
        if not name.startswith("grammars/") and name.endswith((".qvr", ".md"))
    ]
    batch = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=root,
        input="".join(f"{release}:{name}\n" for name in wanted).encode(),
        capture_output=True,
        check=True,
    ).stdout
    return wanted, batch


def generate_grammar(directory: Path) -> None:
    """Run the pinned build tool once and compare its inputs in the offline worker."""
    if sys.platform == "emscripten":
        import shutil
        from tests._comparison import record_comparison

        generated = Path(__file__).resolve().parents[1] / "generated-grammar"
        record_comparison("tree-sitter")
        for name in ("grammar.js", "tree-sitter.json", "package.json"):
            if (directory / name).read_bytes() != (generated / name).read_bytes():
                raise ValueError(f"Tree-sitter input changed: {name}")
        shutil.copytree(generated / "src", directory / "src")
        return
    subprocess.run(
        ["tree-sitter", "generate", "--no-parser"],
        cwd=directory,
        check=True,
        capture_output=True,
    )
