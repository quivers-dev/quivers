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
from time import sleep
import tomllib
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

from panproto_build import compile_panproto, compile_extension
from worker_files import WorkerFiles, adapt_linker, bundle_filesystem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src"
FORGE = "https://repo.prefix.dev/emscripten-forge/6x/emscripten-wasm32/"
PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/"
NPM = "https://registry.npmjs.org/@derthorsten/pyjs/-/"
NOTEBOOK = json.loads((HERE / "notebook-lock.json").read_text())
PURE = {
    "urllib3",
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
    "pygls",
    "lsprotocol",
    "attrs",
    "cattrs",
}


def dependencies(*, test=False) -> dict[str, tuple[str, str]]:
    """Pin platform archives separately and follow the repository lock for Python."""
    deps = {}
    for name, digest in json.loads((HERE / "lock.json").read_bytes()).items():
        host = NPM if name.endswith(".tgz") else FORGE
        deps[name] = (host + name, digest)
    deps["dulwich-1.2.22-py3-none-any.whl"] = (
        "https://files.pythonhosted.org/packages/5a/57/e264e7f210c0e08c8090961d07f485f5023a750cfbd41bcf608dffa49ba0/dulwich-1.2.22-py3-none-any.whl",
        "3e5b37a2af11e92a8ae17d32ea232175b26bcfd99569dadc17342ef100d2a99a",
    )
    deps.update(NOTEBOOK)
    needed = PURE.copy()
    if test:
        for name, digest in json.loads((HERE / "test-lock.json").read_bytes()).items():
            host = PYODIDE if name.endswith(".whl") else FORGE
            if name == "stanc.js":
                host = "https://github.com/stan-dev/stanc3/releases/download/v2.39.0/"
                name_on_registry = name
            elif name == "stanc.LICENSE.txt":
                host = "https://raw.githubusercontent.com/stan-dev/stanc3/v2.39.0/"
                name_on_registry = "LICENSE.txt"
            elif name == "webppl-v0.9.15.js.gz":
                # The upstream scripts/cdnUpload publishes a gzip object.
                host = "https://s3.us-west-2.amazonaws.com/cdn.webppl.org/"
                name_on_registry = name.removesuffix(".gz")
            elif name == "webppl.LICENSE.md":
                host = "https://raw.githubusercontent.com/probmods/webppl/v0.9.15/"
                name_on_registry = "LICENSE.md"
            elif name.startswith("jspm-core-"):
                host = "https://registry.npmjs.org/@jspm/core/-/"
                name_on_registry = name.removeprefix("jspm-")
            else:
                name_on_registry = name
            deps[name] = (host + name_on_registry, digest)
        needed.update(
            """pytest iniconfig pluggy hypothesis sortedcontainers
        jsonschema referencing jsonschema-specifications narwhals python-dateutil
        tzdata cloudpickle joblib threadpoolctl xarray pyro-api pyro-ppl opt-einsum tqdm
        requests certifi idna lairs anyio bases dnspython h11 httpcore httpx markdown-it-py
        mdit-py-plugins mdurl multiformats multiformats-config platformdirs rich textual
        typing-validation websockets charset-normalizer formulae arviz arviz-base arviz-plots
        arviz-stats lazy-loader requests-cache url-normalize mne decorator pooch pymc
        pytensor better-optimize cachetools prompt-toolkit wcwidth xarray-einstats pytest-xdist execnet traitlets
        click colorama colorlog enum-tools inquirerpy owlrl pfzy prettytable pyparsing
        pybtex latexcodec mkdocs markdown pymdown-extensions ghp-import mergedeep mkdocs-get-deps pathspec pyyaml-env-tag
        pyshacl rdflib rich-click roc-validator toml""".split()
        )
    for pkg in tomllib.loads((ROOT / "uv.lock").read_text())["package"]:
        if pkg["name"] in {"blake3", "arcweight"} or (
            test and pkg["name"] == "libipld"
        ):
            source = pkg["sdist"]
            url = source["url"]
            deps[url.split("/")[-1]] = (url, source["hash"].removeprefix("sha256:"))
        if pkg["name"] in needed:
            needed.remove(pkg["name"])
            pure = [w for w in pkg["wheels"] if w["url"].endswith("-none-any.whl")]
            (wheel,) = pure or [
                w
                for w in pkg["wheels"]
                if w["url"].endswith("-cp314-cp314-pyemscripten_2026_0_wasm32.whl")
            ]
            url = wheel["url"]
            deps[url.split("/")[-1]] = (url, wheel["hash"].removeprefix("sha256:"))
    if needed:
        raise ValueError(f"Missing locked dependencies: {needed}")
    return deps


def _download(url: str) -> bytes:
    """Retry transient HTTP failures before checking the pinned digest."""
    request = Request(url, headers={"User-Agent": "quivers-wasm-build"})
    for delay in (2, 8, 32, 0):
        try:
            with urlopen(request, timeout=120) as response:
                return response.read()
        except HTTPError as error:
            if not delay or error.code not in (429, 500, 502, 503, 504):
                raise
            error.close()
            print(f"HTTP {error.code} for {url}, retrying in {delay}s", flush=True)
            sleep(delay)
    raise AssertionError("the final request must return or raise")


def fetch(cache: Path, offline: bool, *, test=False) -> list[Path]:
    """Verify cached files too, before unpacking or compiling anything."""
    cache.mkdir(parents=True, exist_ok=True)

    def get(item):
        name, (url, expected) = item
        path = cache / name
        if not path.exists():
            if offline:
                raise FileNotFoundError(path)
            data = _download(url)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected digest for {url}")
            path.write_bytes(data)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected digest for {path}")
        return path

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(get, dependencies(test=test).items()))


def compile_extensions(work: Path) -> None:
    """Compile the wheel's existing sources against the target ABI."""
    include = work / "include"
    special = SRC / "quivers/special"
    native = runpy.run_path(str(special / "_native_build.py"))
    (work / "incomplete_coefficients.h").write_text(native["_coefficient_header"]())
    # The 2.15 Emscripten stable headers use std::time without including ctime.
    subprocess.run(
        [
            "em++",
            "-sSIDE_MODULE=1",
            "-std=c++20",
            "-O3",
            # Use SIMD for the same pointwise loops the wheel vectorizes.
            # Keep strict IEEE operations, including the ATen reduction order.
            "-msimd128",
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


def archive(out: Path, work: Path, wheels: list[Path], modules: WorkerFiles) -> None:
    """Pack the runtime without host binaries, bytecode or a native installation."""
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    metadata = f"Metadata-Version: 2.3\nName: quivers\nVersion: {version}\n"
    with (
        tarfile.open(out / "quivers.tar.gz", "w:gz", compresslevel=5) as bundle,
        tarfile.open(out / "migrations.tar.gz", "w:gz", compresslevel=5) as history,
    ):

        def add(name, data):
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            if entry.size >= 2**20:
                print("Runtime file", name, entry.size)
            # Panproto opens a repository, including its refs, index and
            # objects. Keep it on one filesystem with the parser snapshots.
            if name.startswith("quivers/cli/migrations/_grammar_vcs/"):
                history.addfile(entry, io.BytesIO(data))
            elif name.endswith((".py", ".pyi", ".c")) or (
                entry.size >= 8192 and not name.endswith(".so")
            ):
                modules.source(
                    "/lib/python3.14/site-packages/" + name, io.BytesIO(data)
                )
            elif name.endswith(".so") and entry.size >= 2**20:
                modules.store("/lib/python3.14/site-packages/" + name, io.BytesIO(data))
            else:
                bundle.addfile(entry, io.BytesIO(data))

        info = f"quivers-{version}.dist-info"
        add(info + "/METADATA", metadata.encode())
        add("qvr_browser_git.py", (HERE / "browser_git.py").read_bytes())
        add(info + "/LICENSE", (ROOT / "LICENSE").read_bytes())
        # Follow the wheel's package selection, including transpiler runtimes.
        for path in (
            subprocess.check_output(["git", "ls-files", "-z", "src/quivers"], cwd=ROOT)
            .decode()
            .rstrip("\0")
            .split("\0")
        ):
            file = ROOT / path
            if file.is_file():
                add(file.relative_to(SRC).as_posix(), file.read_bytes())
        wheel = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"][
            "build"
        ]["targets"]["wheel"]
        for path, dest in wheel["force-include"].items():
            source = ROOT / path
            if source.is_file():
                add(dest, source.read_bytes())
            else:
                for file in sorted(source.rglob("*")):
                    if file.is_file():
                        add(
                            dest + "/" + file.relative_to(source).as_posix(),
                            file.read_bytes(),
                        )
        add(
            "quivers/special/_incomplete_torch.wasm",
            (work / "_incomplete_torch.so").read_bytes(),
        )
        for path in sorted((work / "arcweight").iterdir()):
            add("arcweight/" + path.name, path.read_bytes())
        add("panproto/__init__.py", b"from ._native import *\n")
        add("panproto/_native.so", (work / "_native.wasm").read_bytes())
        add("_qvr_wat.so", (work / "_qvr_wat.wasm").read_bytes())
        add("blake3.so", (work / "blake3.wasm").read_bytes())
        add("blake3.LICENSE", (work / "blake3.LICENSE").read_bytes())
        add("panproto/LICENSE", (work / "LICENSE").read_bytes())
        parser = runpy.run_path(str(SRC / "quivers/_grammar_build.py"))
        files = parser["_bundle_parsers"](
            ROOT / "grammars/qvr",
            work,
            compiler="emcc",
            flags=parser["_EMSCRIPTEN_FLAGS"],
            extension=".so",
            platform="emscripten-wasm32",
        )
        for source, dest in files.items():
            if dest.startswith("quivers/cli/migrations/"):
                history.add(source, dest)
            else:
                add(dest, Path(source).read_bytes())
        for wheel in wheels:
            with zipfile.ZipFile(wheel) as z:
                for name in z.namelist():
                    if not name.endswith("/") and "tests" not in name.split("/"):
                        add(name, z.read(name))


def bundle_notebook(out: Path, files: list[Path]) -> None:
    """Bundle only JupyterLite's kernel and its message dependencies."""
    with tempfile.TemporaryDirectory() as temp:
        for path in list(files):
            if path.name not in NOTEBOOK:
                continue
            files.remove(path)
            if path.suffix == ".LICENSE":
                shutil.copyfile(path, out / path.name)
                continue
            member = {
                "jupyterlab": "lib/kernel/messages.js",
                "jupyterlite": "lib/kernel/base.js",
            }.get(path.stem, "dist/index.es6.js")
            with tarfile.open(path) as archive:
                source = archive.extractfile("package/" + member)
                if source is None:
                    raise ValueError(f"Missing {member} in {path}")
                (Path(temp) / (path.stem + ".js")).write_bytes(source.read())
        subprocess.run(["node", HERE / "bundle-notebook.mjs", temp, out], check=True)


def bundle_workers(out: Path, pyjs: Path, cache: Path, offline: bool) -> None:
    """Check the isolated interpreter bundle before compiling native extensions."""
    with tarfile.open(pyjs) as npm:
        for item in npm:
            if item.name.startswith(
                ("package/dist/", "package/assets/wasm32/", "package/LICENSE")
            ):
                npm.extract(item, out, filter="data")
    # The pinned CPython ABI reports data stack use but cannot observe
    # browser call depth. Apply the existing trashcan to both limits.
    image = out / "package/assets/wasm32/pyjs_runtime_browser.wasm"
    expected = "70e51211d7779dcca5fc8a575bdf477a73a462ea83e957aa18cf06eba48c0345"
    if hashlib.sha256(image.read_bytes()).hexdigest() != expected:
        raise ValueError("Review CPython deallocator before changing the pyjs image")
    subprocess.run(
        [
            "cargo",
            "run",
            "--locked",
            *(["--offline"] if offline else []),
            "--manifest-path",
            HERE / "assembler/Cargo.toml",
            "--target-dir",
            cache / "worker-target",
            "--bin",
            "worker-stack",
            "--",
            image,
        ],
        check=True,
    )
    adapt_linker(image.with_suffix(".mjs"))
    bundle_filesystem(out)
    shutil.copyfile(HERE / "interpreter.js", out / "interpreter.js")
    subprocess.run(["node", HERE / "bundle-chains.mjs", out], check=True)


def _compact_cpu_library(image: bytes, work: Path) -> bytes:
    """Optimize the pinned CPU side module before packaging it for Chromium."""
    compiler = shutil.which("emcc")
    if not compiler:
        raise FileNotFoundError("emcc")
    optimizer = Path(compiler).resolve().parents[1] / "bin/wasm-opt"
    original = work / "libtorch_cpu.so"
    compact = work / "libtorch_cpu.compact.so"
    original.write_bytes(image)
    # Keep all exported operators and the original floating point semantics.
    # Bound Binaryen's parallelism on the hosted builder.
    subprocess.run(
        # The stripped DSO has no target_features section. Restrict the
        # encoder to the worker ABI. In particular, enabling every proposal
        # emits compact imports which the pinned Node runtime cannot read.
        [
            optimizer,
            original,
            "--enable-mutable-globals",
            "--enable-nontrapping-float-to-int",
            "--enable-sign-ext",
            "--enable-simd",
            "--enable-bulk-memory",
            "--enable-reference-types",
            "--enable-multivalue",
            "--enable-exception-handling",
            "-Oz",
            "-o",
            compact,
        ],
        env={**os.environ, "BINARYEN_CORES": "2"},
        check=True,
    )
    result = compact.read_bytes()
    print("LibTorch CPU image", len(image), "bytes before,", len(result), "after")
    if len(result) >= len(image):
        return image
    subprocess.run([work / "worker-stack", "--table", compact], check=True)
    subprocess.run(
        ["node", HERE / "check-side-module.mjs", original, compact], check=True
    )
    return compact.read_bytes()


def runtime_package(source: Path, dest: Path, work: Path, modules: WorkerFiles) -> None:
    """Keep build inputs on the builder, out of every worker's filesystem."""
    if not source.name.startswith(
        ("libtorch-", "pytorch-", "openblas-", "numpy-", "scipy-")
    ):
        shutil.copyfile(source, dest)
        return
    # PyJS reads conda metadata and applies prefix relocation itself.
    # Retain metadata, licenses, links, all Python modules and shared libraries.
    # A .a archive or a header can only be consumed by a separate build.
    kept = removed = 0
    with (
        tarfile.open(source, "r|bz2") as package,
        tarfile.open(dest, "w|bz2", compresslevel=5) as runtime,
    ):
        for item in package:
            path = Path(item.name)
            if source.name.startswith("libtorch-") and item.name.startswith("include/"):
                package.extract(item, work, filter="data")
            # TorchInductor's bundled compiler consumes its own sysroot
            # in the browser. Only headers for the host build can go.
            sysroot = item.name.startswith(
                "lib/python3.14/site-packages/torch/_inductor/wasm/sysroot/"
            )
            if (
                not item.name.startswith("info/")
                and not sysroot
                and ("include" in path.parts or path.suffix == ".a")
            ):
                removed += item.size
                continue
            kept += item.size
            if item.size >= 2**20:
                print("Runtime file", item.name, item.size)
            content = package.extractfile(item) if item.isfile() else None
            if (
                content is not None
                and item.name.startswith("lib/")
                and (path.suffix in {".py", ".pyi"} or sysroot)
            ):
                modules.source("/" + item.name, content)
            elif content is not None and path.suffix == ".so" and item.size >= 2**20:
                if item.name == "lib/libtorch_cpu.so":
                    content = io.BytesIO(_compact_cpu_library(content.read(), work))
                modules.store("/" + item.name, content)
            else:
                runtime.addfile(item, content)
    print(source.name, "runtime bytes", kept, "build-only bytes", removed)


def build(out: Path, work: Path, files: list[Path]) -> None:
    """Use the Emscripten headers matching the worker's Python and LibTorch."""
    packages = []
    modules = WorkerFiles(out)
    wheels = []
    for file in files:
        if file.suffix == ".whl":
            wheels.append(file)
            continue
        runtime_package(file, out / file.name, work, modules)
        packages.append(file.name)
    compile_extensions(work)
    archive(out, work, wheels, modules)
    modules.finish()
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
    pyjs = next(f for f in files if f.name.startswith("pyjs-"))
    files.remove(pyjs)
    bundle_workers(args.output, pyjs, args.cache, args.offline)
    bundle_notebook(args.output, files)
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
        # Maturin puts the package at the root of the sdist and leaves the
        # PyO3 crate in its workspace. Compile that crate with its own lock.
        source = next(f for f in files if f.name.startswith("arcweight-"))
        files.remove(source)
        with tarfile.open(source) as crate:
            crate.extractall(work, filter="data")
        lib = Path(work) / source.name.removesuffix(".tar.gz")
        arcweight = compile_extension(
            lib,
            args.cache.resolve() / "arcweight-target",
            args.offline,
            "_arcweight",
            "release",
            "--locked",
            "-p",
            "arcweight-python",
            "--lib",
        )
        package = Path(work) / "arcweight"
        shutil.copytree(lib / "arcweight", package)
        shutil.copyfile(arcweight, package / "_arcweight.so")
        shutil.copyfile(lib / "LICENSE", package / "LICENSE")
        assembler = compile_extension(
            HERE / "assembler",
            args.cache.resolve() / "wat-target",
            args.offline,
            "_qvr_wat",
            "release",
            "--locked",
            "--lib",
        )
        shutil.copyfile(assembler, Path(work) / "_qvr_wat.wasm")
        artifact = compile_panproto(
            args.panproto, Path(work), args.cache.resolve() / "target", args.offline
        )
        shutil.copyfile(artifact, Path(work) / "_native.wasm")
        shutil.copy(args.cache.resolve() / "worker-target/debug/worker-stack", work)
        build(args.output, Path(work), files)


if __name__ == "__main__":
    main()
