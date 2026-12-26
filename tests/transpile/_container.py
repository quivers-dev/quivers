"""Run a target-language probe in its assigned image, independently of QVR."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

# These targets lack a browser compiler or sampler in the current bundle.
# Only their reference measurements can be requested from a hosted runner.
SCRIPTS = {
    "bugs": {"jags.py"},
    "edward2": {"edward2.py", "half_student_edward2.py", "qiec_python.py"},
    "jags": {"jags.py"},
    "julia": {"turing.jl", "gen.jl", "qiec_julia.jl"},
    "numpyro": {"numpyro.py", "qiec_python.py"},
    "stan": {"stan.py"},
}


def probe_command(image, scratch, entry, extension=None, *, isolated=False):
    """Use the same image entrypoint, mount and extension on both test paths."""
    argv = ["docker", "run", "--rm"]
    if isolated:
        # Do not leave a root-owned __pycache__ under the runner's
        # temporary bind mount when the probe imports _reshape.
        argv.extend(
            ["--network=none", "--pull=never", "-e", "PYTHONDONTWRITEBYTECODE=1"]
        )
    argv.extend(["-v", f"{scratch.resolve()}:/io", "-w", "/io"])
    if extension is not None:
        argv.extend(["-e", f"FIXTURE_EXT={extension}"])
    return [*argv, image, f"/io/{entry}"]


def _language(request):
    """Run a language CLI without access to the checkout or network."""
    tool = request["tool"]
    if tool not in {"scheme", "julia", "jags", "node"}:
        raise ValueError("Unassigned language")
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for name, data in request["files"].items():
            if name != Path(name).name or name in {"", ".", ".."}:
                raise ValueError("Invalid language input name")
            (scratch / name).write_text(data)
        command = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network=none",
            "--pull=never",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-e",
            "HOME=/tmp",
            "-v",
            f"{scratch.resolve()}:/io",
            "-w",
            "/io",
            "panproto-test-languages",
            "chezscheme" if tool == "scheme" else tool,
            *request["args"],
        ]
        result = subprocess.run(
            command,
            input=request["input"] or "",
            capture_output=True,
            text=True,
            timeout=min(float(request["timeout"]), 600),
        )
        return {
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "files": {
                path.name: path.read_text()
                for path in scratch.iterdir()
                if tool == "jags"
                and path.name not in request["files"]
                and not path.is_symlink()
                and path.is_file()
            },
        }


def _parser_module(request):
    """Compile only an exact checkout snapshot, with fixed compiler flags."""
    root = Path(__file__).resolve().parents[2]
    build = runpy.run_path(str(root / "src/quivers/_grammar_build.py"))
    if set(request) != {"image", "digest"}:
        raise ValueError("Expected a parser digest only")
    for source in (root / "grammars/qvr/vcs/parsers").glob("*/source"):
        if not (source / "src/parser.c").is_file():
            continue
        if build["_grammar_source_digest"](source) == request["digest"]:
            with tempfile.TemporaryDirectory() as tmp:
                library = Path(tmp) / "qvr.so"
                build["_compile_shared_lib_to"](
                    source,
                    library,
                    compiler="emcc",
                    flags=build["_EMSCRIPTEN_FLAGS"],
                    wasm=True,
                )
                return base64.b64encode(library.read_bytes()).decode("ascii")
    raise ValueError("Source does not match a checked parser snapshot")


def measure(request, allowed):
    """Return only the foreign runtime's measurement, never a QVR result."""
    name = request["image"]
    if name not in allowed:
        raise ValueError("Unassigned comparison target")
    if name == "emcc":
        return _parser_module(request)
    if name == "languages":
        return _language(request)
    script = request["script"]
    if script not in SCRIPTS.get(name, ()):
        raise ValueError("Unassigned comparison target")
    root = Path(__file__).parent / "probes" / "_scripts"
    ext = request["extension"]
    if ext not in (None, "py", "jl", "bugs", "jags", "stan"):
        raise ValueError("Invalid probe extension")
    entry = script if ext is None else "probe.py"
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for filename, data in request["files"].items():
            if (
                not filename
                or Path(filename).name != filename
                or filename in (".", "..", "result.json")
            ):
                raise ValueError("Invalid probe input name")
            (scratch / filename).write_bytes(base64.b64decode(data, validate=True))
        # Only the checkout determines the script. Verify that the worker
        # staged the same bytes the native probe would execute.
        for staged, original in [
            (entry, script),
            ("_reshape.py", "_reshape.py"),
            ("_reshape.jl", "_reshape.jl"),
        ]:
            path = scratch / staged
            if staged == entry or path.exists():
                if path.read_bytes() != (root / original).read_bytes():
                    raise ValueError("Probe script differs from checkout")
        argv = probe_command(
            "panproto-test-" + name, scratch, entry, ext, isolated=True
        )
        completed = subprocess.run(
            argv,
            timeout=min(float(request["timeout"]), 1800),
            capture_output=True,
            text=True,
        )
        # A program can reject a datum. Preserve that outcome across
        # the worker boundary, separately from transport or runner failures.
        if completed.returncode == 1:
            return {
                "probe_exit": 1,
                "stderr": completed.stderr,
                "stdout": completed.stdout,
            }
        completed.check_returncode()
        result = scratch / "result.json"
        if result.is_symlink() or not result.is_file():
            raise RuntimeError("Expected a regular probe result file")
        return json.loads(result.read_bytes())


if __name__ == "__main__":
    json.dump(
        measure(json.load(sys.stdin), os.environ["QVR_WASM_ORACLES"].split()),
        sys.stdout,
    )
