"""Prepare the existing test suite for the browser, separately from the application."""

import argparse
import gzip
import io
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


def _single_thread_progress(text: str) -> str:
    """Keep MNE's progress counters and final refresh without a polling thread."""
    # MNE 1.13.2 starts an updater even when progress output is disabled
    # and n_jobs=1. Only change the copy unpacked for the browser.
    for call in ("self._thread.start()", "self._thread.join()"):
        line = f"        {call}\n"
        if text.count(line) != 1:
            raise ValueError(
                "Review the MNE worker progress adapter after upgrading MNE"
            )
        text = text.replace(line, "")
    return text


def _add_wheel(bundle: tarfile.TarFile, path: Path) -> None:
    """Stream each wheel into the worker filesystem without staging an unpacked copy."""
    with zipfile.ZipFile(path) as wheel:
        for member in wheel.infolist():
            if member.is_dir():
                continue
            name = member.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"Invalid path in {path}: {name}")
            entry = tarfile.TarInfo(f"vendor/{name}")
            entry.size = member.file_size
            with wheel.open(member) as data:
                if name == "mne/utils/progressbar.py":
                    adapted = _single_thread_progress(data.read().decode()).encode()
                    entry.size = len(adapted)
                    bundle.addfile(entry, io.BytesIO(adapted))
                else:
                    bundle.addfile(entry, data)


def beta_inputs():
    """Freeze the six native input points and raw Torch terms, without QVR scores."""
    import dataclasses
    import torch
    from tests.transpile import _gallery_data
    from tests.transpile._analytic_references import beta_regression_terms

    source = build.ROOT / "docs/examples/source/beta_regression.qvr"
    dataset = _gallery_data.load_gallery_data(source)
    if dataset is None:
        raise ValueError("Missing beta regression input data")
    for point in _gallery_data.points_from_dataset(dataset):
        row = {"point": dataclasses.asdict(point)}
        for key, dtype in [("single", torch.float32), ("double", torch.float64)]:
            terms = beta_regression_terms(dataset, point, dtype=dtype)
            row[key] = {name: x.item() for name, x in terms.items()}
        yield row


def prepare(out: Path, cache: Path, offline: bool, gallery: Path | None) -> None:
    """Prepare a local test archive from the same checkout as the runtime."""
    out.mkdir(parents=True, exist_ok=True)
    normal = build.dependencies()
    sys.path.insert(0, str(build.ROOT))
    from tests._checkout import (
        checkout_files,
        distribution_records,
        generate_grammar,
        release_blobs,
    )

    from tests.cli.release_values.compare_releases import EXPORTED

    urls = []
    wheels = []
    os.environ.setdefault("EM_CACHE", str(cache.resolve() / "emscripten"))
    with tempfile.TemporaryDirectory() as tmp:
        for path in build.fetch(cache, offline, test=True):
            if path.name in normal:
                continue
            if path.name == "webppl-v0.9.15.js.gz":
                (out / "webppl.js").write_bytes(gzip.decompress(path.read_bytes()))
            elif path.name in {"stanc.js", "stanc.LICENSE.txt", "webppl.LICENSE.md"}:
                shutil.copyfile(path, out / path.name)
            elif path.name.startswith("jspm-core-"):
                with tarfile.open(path) as package:
                    for entry in package:
                        if (
                            entry.name.startswith("package/nodelibs/browser/")
                            or entry.name == "package/LICENSE"
                        ):
                            package.extract(entry, out / "jspm", filter="data")
            elif path.name.startswith("libipld-"):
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
                wheels.append(path)
            else:
                urls.append(path.name)
                shutil.copyfile(path, out / path.name)
        # Playwright encodes each fulfilled route as one base64 DevTools
        # message. Keep the checkout and installed dependencies separate.
        with (
            tarfile.open(out / "suite.tar.gz", "w:gz", compresslevel=2) as bundle,
            tarfile.open(out / "checkout.tar.gz", "w:gz", compresslevel=2) as checkout,
        ):
            bundle.add(tmp, "vendor")
            # Preserve the Git stream and generated files independently of
            # the current source tree. The assertions run in Chromium.
            release = "v0.72.0"
            names, objects = release_blobs(build.ROOT, release)
            tag = Path(tmp) / release
            tag.mkdir()
            (tag / "names.json").write_text(json.dumps(names))
            (tag / "objects").write_bytes(objects)
            bundle.add(tag, f"releases/{release}")
            # Keep Git's committed lexicons separate from the working files.
            committed = subprocess.check_output(
                ["git", "archive", "HEAD", "lexicons"], cwd=build.ROOT
            )
            with tarfile.open(fileobj=io.BytesIO(committed)) as archive:
                archive.extractall(tag.parent / "HEAD", filter="data")
            bundle.add(tag.parent / "HEAD", "releases/HEAD")
            generated = Path(tmp) / "generated-grammar"
            generated.mkdir()
            for name in ("grammar.js", "tree-sitter.json", "package.json"):
                shutil.copy2(build.ROOT / "grammars/qvr" / name, generated / name)
            generate_grammar(generated)
            bundle.add(generated, generated.name)
            for wheel in wheels:
                _add_wheel(bundle, wheel)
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
                        "demos",
                        ".config",
                        "grammars",
                        "editors",
                        "docs",
                        "lexicons",
                        ".github",
                        "*.toml",
                        "*.md",
                        ":(top,glob)*",
                    ],
                    cwd=build.ROOT,
                )
                .decode()
                .strip("\0")
                .split("\0")
            )
            # The worker has no .git. Keep HEAD's exact blob IDs so it can
            # verify the mounted files instead of unpacking a second checkout.
            tree = subprocess.check_output(
                ["git", "ls-tree", "-rz", "HEAD", "--", *EXPORTED], cwd=build.ROOT
            )
            inventory = {
                "HEAD": {
                    name: entry.split()[2]
                    for record in tree.decode().rstrip("\0").split("\0")
                    for entry, name in [record.split("\t", 1)]
                },
                "tracked": {
                    path: checkout_files(build.ROOT, path)
                    for path in (
                        ".",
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
            checkout.add(snapshot, "checkout.json")
            snapshot.write_text(json.dumps(distribution_records()))
            bundle.add(snapshot, "distributions.json")
            snapshot.write_text(json.dumps(list(beta_inputs()), allow_nan=False))
            bundle.add(snapshot, "beta-inputs.json")
            for path in sorted(
                set(paths) | set(inventory["including_untracked"]["*.qvr"])
            ):
                if path.startswith(("src/quivers/", "grammars/qvr/vcs/.panproto/")):
                    continue
                if (
                    path.startswith("grammars/qvr/vcs/parsers/")
                    and "/source/src/" in path
                ):
                    # run_suite.py mounts these from the verified parser bundle.
                    continue
                file = build.ROOT / path
                if file.is_file() and not file.is_symlink():
                    checkout.add(file, path, recursive=False)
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
