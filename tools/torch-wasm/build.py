"""Assemble a self-hosted CPython/PyTorch worker from a Quivers checkout."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
from urllib.request import Request, urlopen
import zipfile

from panproto_build import compile_panproto, compile_extension

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src"
FORGE = "https://repo.prefix.dev/emscripten-forge/6x/emscripten-wasm32/"
NPM = "https://registry.npmjs.org/@derthorsten/pyjs/-/"
PURE = {
    "networkx",
    "sympy",
    "mpmath",
    "typing-extensions",
    "filelock",
    "jinja2",
    "fsspec",
    "setuptools",
    "packaging",
    "tomlkit",
    "pygments",
    "didactic",
}


def dependencies() -> dict[str, tuple[str, str]]:
    """Pin platform archives separately and follow the repository lock for Python."""
    deps = {}
    for name, digest in json.loads((HERE / "lock.json").read_bytes()).items():
        host = NPM if name.endswith(".tgz") else FORGE
        deps[name] = (host + name, digest)
    needed = PURE.copy()
    for pkg in tomllib.loads((ROOT / "uv.lock").read_text())["package"]:
        if pkg["name"] == "blake3":
            source = pkg["sdist"]
            url = source["url"]
            deps[url.split("/")[-1]] = (url, source["hash"].removeprefix("sha256:"))
        if pkg["name"] in PURE:
            needed.remove(pkg["name"])
            (wheel,) = [w for w in pkg["wheels"] if w["url"].endswith("-none-any.whl")]
            url = wheel["url"]
            deps[url.split("/")[-1]] = (url, wheel["hash"].removeprefix("sha256:"))
    if needed:
        raise ValueError(f"Missing locked dependencies: {needed}")
    return deps


def fetch(cache: Path, offline: bool) -> list[Path]:
    """Verify cached files too, before unpacking or compiling anything."""
    cache.mkdir(parents=True, exist_ok=True)

    def get(item):
        name, (url, expected) = item
        path = cache / name
        if not path.exists():
            if offline:
                raise FileNotFoundError(path)
            with urlopen(
                Request(url, headers={"User-Agent": "quivers-wasm-build"}), timeout=120
            ) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected digest for {url}")
            path.write_bytes(data)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected digest for {path}")
        return path

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(get, dependencies().items()))


def compile_extensions(work: Path) -> None:
    """Compile the wheel's existing sources against the target ABI."""
    include = work / "include"
    grammar = ROOT / "grammars/qvr"
    parser = runpy.run_path(str(SRC / "quivers/_grammar_build.py"))
    library = work / (parser["_NATIVE_LIBRARY_STEM"] + ".so")
    sources = parser["_grammar_source_files"](grammar)
    command = parser["_compile_command"](
        "emcc", grammar / "src", [p for p in sources if p.suffix == ".c"], library
    )
    subprocess.run([*command, "-sSIDE_MODULE=1"], check=True)
    manifest = parser["_native_manifest_data"](grammar, library)
    manifest["platform"] = "emscripten-wasm32"
    (work / "manifest.json").write_text(json.dumps(manifest))
    special = SRC / "quivers/special"
    native = runpy.run_path(str(special / "_native_build.py"))
    (work / "incomplete_coefficients.h").write_text(native["_coefficient_header"]())
    # The 2.15 Emscripten stable headers use std::time without including ctime.
    subprocess.run(
        [
            "em++",
            "-sSIDE_MODULE=1",
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-fwasm-exceptions",
            "-DTORCH_TARGET_VERSION=" + native["_TORCH_ABI"],
            "-include",
            "ctime",
            "-I",
            include,
            "-I",
            work,
            *(special / s for s in native["_SOURCES"]),
            "-o",
            work / "_incomplete_torch.so",
        ],
        check=True,
    )


def archive(out: Path, work: Path, wheels: list[Path]) -> None:
    """Pack the runtime without host binaries, bytecode or a native installation."""
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    metadata = f"Metadata-Version: 2.3\nName: quivers\nVersion: {version}\n"
    with tarfile.open(out / "quivers.tar.gz", "w:gz", compresslevel=5) as bundle:

        def add(name, data):
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            bundle.addfile(entry, io.BytesIO(data))

        info = f"quivers-{version}.dist-info"
        add(info + "/METADATA", metadata.encode())
        add(info + "/LICENSE", (ROOT / "LICENSE").read_bytes())
        for file in sorted((SRC / "quivers").rglob("*")):
            if file.is_file() and (
                file.suffix in (".py", ".json", ".qvr", ".md", ".toml")
                or "stdlib" in file.parts
                and "__pycache__" not in file.parts
            ):
                add(file.relative_to(SRC).as_posix(), file.read_bytes())
        add(
            "quivers/special/_incomplete_torch.so",
            (work / "_incomplete_torch.so").read_bytes(),
        )
        add("panproto/__init__.py", b"from ._native import *\n")
        add("panproto/_native.so", (work / "_native.wasm").read_bytes())
        add("blake3.so", (work / "blake3.wasm").read_bytes())
        add("blake3.LICENSE", (work / "blake3.LICENSE").read_bytes())
        add("panproto/LICENSE", (work / "LICENSE").read_bytes())
        for file in (ROOT / "grammars/qvr/src").rglob("*"):
            if file.is_file():
                add(
                    "quivers/dsl/_grammar_data/"
                    + file.relative_to(ROOT / "grammars/qvr").as_posix(),
                    file.read_bytes(),
                )
        for file in (
            work / "manifest.json",
            work / json.loads((work / "manifest.json").read_text())["library"],
        ):
            add("quivers/dsl/_grammar_native/" + file.name, file.read_bytes())
        for wheel in wheels:
            with zipfile.ZipFile(wheel) as z:
                for name in z.namelist():
                    if not name.endswith("/") and "tests" not in name.split("/"):
                        add(name, z.read(name))


def build(out: Path, work: Path, files: list[Path]) -> None:
    """Use the Emscripten headers matching the worker's Python and LibTorch."""
    packages = []
    wheels = []
    for file in files:
        if file.suffix == ".whl":
            wheels.append(file)
            continue
        if file.suffix == ".tgz":
            with tarfile.open(file) as npm:
                for item in npm:
                    if item.name.startswith(
                        ("package/dist/", "package/assets/wasm32/", "package/LICENSE")
                    ):
                        npm.extract(item, out, filter="data")
            continue
        if file.name.startswith("libtorch-"):
            with tarfile.open(file) as headers:
                for item in headers:
                    if item.name.startswith("include/"):
                        headers.extract(item, work, filter="data")
        shutil.copyfile(file, out / file.name)
        packages.append(file.name)
    compile_extensions(work)
    archive(out, work, wheels)
    (out / "packages.json").write_text(json.dumps(packages))
    for name in ("runtime.js", "example.py", "example.qvr", "worker.js", "index.html"):
        shutil.copyfile(HERE / name, out / name)


def main() -> None:
    """Build an independent static directory, with optional offline rebuilds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / ".venv/torch-wasm-cache")
    parser.add_argument(
        "--panproto",
        required=True,
        type=Path,
        help="Panproto Git repository containing v0.79.0",
    )
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    files = fetch(args.cache, args.offline)
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("EM_CACHE", str(args.cache.resolve() / "emscripten"))
    with tempfile.TemporaryDirectory() as work:
        source = next(f for f in files if f.name.startswith("blake3-"))
        files.remove(source)
        with tarfile.open(source) as crate:
            crate.extractall(work, filter="data")
        lib = Path(work) / source.name.removesuffix(".tar.gz")
        digest = compile_extension(
            lib,
            args.cache.resolve() / "hash-target",
            args.offline,
            "blake3",
            "release",
            "--locked",
        )
        shutil.copyfile(digest, Path(work) / "blake3.wasm")
        shutil.copyfile(lib / "LICENSE", Path(work) / "blake3.LICENSE")
        artifact = compile_panproto(
            args.panproto, Path(work), args.cache.resolve() / "target", args.offline
        )
        shutil.copyfile(artifact, Path(work) / "_native.wasm")
        build(args.output, Path(work), files)


if __name__ == "__main__":
    main()
