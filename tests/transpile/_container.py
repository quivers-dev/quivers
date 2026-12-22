"""Run a target-language probe in its assigned image, independently of QVR."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# These targets lack a browser compiler or sampler in the current bundle.
# Only their reference measurements can be requested from a hosted runner.
SCRIPTS = {
    "bugs": {"jags.py"},
    "edward2": {"edward2.py", "half_student_edward2.py"},
    "jags": {"jags.py"},
    "julia": {"turing.jl", "gen.jl"},
    "numpyro": {"numpyro.py"},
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


def measure(request, allowed):
    """Return only the foreign runtime's measurement, never a QVR result."""
    name = request["image"]
    if name == "scheme" and name in allowed:
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            (scratch / "model.scm").write_text(request["source"])
            result = subprocess.run(
                probe_command(
                    "panproto-test-scheme", scratch, "model.scm", isolated=True
                ),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=min(float(request["timeout"]), 600),
            )
            return {
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
    script = request["script"]
    if name not in allowed or script not in SCRIPTS.get(name, ()):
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
        subprocess.run(
            argv,
            timeout=min(float(request["timeout"]), 1800),
            stdout=sys.stderr,
            check=True,
        )
        result = scratch / "result.json"
        if result.is_symlink() or not result.is_file():
            raise RuntimeError("Expected a regular probe result file")
        return json.loads(result.read_bytes())


if __name__ == "__main__":
    json.dump(
        measure(json.load(sys.stdin), os.environ["QVR_WASM_ORACLES"].split()),
        sys.stdout,
    )
