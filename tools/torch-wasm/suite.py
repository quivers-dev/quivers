"""Prepare the existing test suite for the browser, separately from the application."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile

import build
from panproto_build import compile_extension


def add_gallery(bundle: tarfile.TarFile, gallery: Path) -> None:
    """Include the offline package cache, excluding Git mirrors and credentials."""
    source = Path("docs/examples/source")
    for manifest in sorted((build.ROOT / source).glob("*/qvr.toml")):
        if not tomllib.loads(manifest.read_text()).get("dependencies"):
            continue
        name = manifest.parent.name
        root = gallery / name
        if (root / "qvr.toml").read_bytes() != manifest.read_bytes():
            raise ValueError(f"Stale gallery manifest for {name}")
        lock = root / "qvr.lock"
        bundle.add(lock, str(source / name / lock.name))
        for kind in ("releases", "src"):
            directory = root / ".qvr" / "packages" / kind
            for file in sorted(directory.rglob("*")):
                rel = file.relative_to(root)
                if file.is_file() and not file.is_symlink() and ".git" not in rel.parts:
                    bundle.add(file, str(source / name / rel), recursive=False)


def prepare(out: Path, cache: Path, offline: bool, gallery: Path | None) -> None:
    """Prepare a local test archive from the same checkout as the runtime."""
    out.mkdir(parents=True, exist_ok=True)
    normal = build.dependencies()
    sys.path.insert(0, str(build.ROOT))
    from tests._checkout import checkout_files

    urls = []
    os.environ.setdefault("EM_CACHE", str(cache.resolve() / "emscripten"))
    with tempfile.TemporaryDirectory() as tmp:
        for path in build.fetch(cache, offline, test=True):
            if path.name in normal:
                continue
            if path.name.startswith("libipld-"):
                with tempfile.TemporaryDirectory() as work:
                    with tarfile.open(path) as crate:
                        crate.extractall(work, filter="data")
                    root = Path(work) / path.name.removesuffix(".tar.gz")
                    lib = compile_extension(
                        root,
                        cache.resolve() / "ipld-target",
                        offline,
                        "libipld",
                        "release",
                        "--features",
                        "pyo3/extension-module",
                        init="_libipld",
                    )
                    pkg = Path(tmp) / "libipld"
                    shutil.copytree(root / "python/libipld", pkg)
                    shutil.copyfile(lib, pkg / "_libipld.so")
                    shutil.copyfile(root / "LICENSE", pkg / "LICENSE")
            elif path.suffix == ".whl":
                with zipfile.ZipFile(path) as z:
                    z.extractall(tmp)
            else:
                urls.append(path.name)
                shutil.copyfile(path, out / path.name)
        with tarfile.open(out / "suite.tar.gz", "w:gz", compresslevel=2) as bundle:
            bundle.add(tmp, "vendor")
            if gallery is not None:
                add_gallery(bundle, gallery)
            paths = (
                subprocess.check_output(
                    [
                        "git",
                        "ls-files",
                        "-z",
                        "--",
                        "tests",
                        "tools",
                        "scripts",
                        ".config",
                        "grammars/qvr/vcs/*.py",
                        "grammars/qvr/queries",
                        "grammars/qvr/src",
                        "grammars/qvr/grammar.js",
                        "grammars/qvr/tree-sitter.json",
                        "grammars/qvr/package.json",
                        "docs",
                        "lexicons",
                        ".github",
                        "*.toml",
                        "*.md",
                        "conftest.py",
                        "uv.lock",
                        "LICENSE",
                        "regression.qvr",
                        "mkdocs.yml",
                    ],
                    cwd=build.ROOT,
                )
                .decode()
                .strip("\0")
                .split("\0")
            )
            inventory = {
                "tracked": {
                    path: checkout_files(build.ROOT, path)
                    for path in (
                        "docs",
                        "README.md",
                        "grammars/qvr/vcs/.panproto/objects",
                    )
                },
                "including_untracked": {
                    "*.qvr": checkout_files(build.ROOT, "*.qvr", untracked=True)
                },
            }
            snapshot = Path(tmp) / "checkout.json"
            snapshot.write_text(json.dumps(inventory))
            bundle.add(snapshot, "checkout.json")
            for path in sorted(
                set(paths) | set(inventory["including_untracked"]["*.qvr"])
            ):
                if path.startswith(("src/quivers/", "grammars/qvr/vcs/.panproto/")):
                    continue
                file = build.ROOT / path
                if file.is_file() and not file.is_symlink():
                    bundle.add(file, path, recursive=False)
    (out / "suite.json").write_text(json.dumps(urls))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, default=build.ROOT / ".venv/torch-wasm-cache")
    p.add_argument("--offline", action="store_true")
    p.add_argument(
        "--gallery",
        type=Path,
        help="Gallery source directory after running tools/fetch_gallery_packages.py",
    )
    args = p.parse_args()
    prepare(args.output, args.cache, args.offline, args.gallery)
