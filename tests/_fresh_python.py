"""Run import probes in a fresh CPython interpreter on either host."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


def fresh_python(
    script: str,
    *arguments: str,
    ignore_warnings: bool = False,
    timeout: int | None = None,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    options = ["-W", "ignore"] if ignore_warnings else []
    command = [sys.executable, *options, "-c", script, *arguments]
    if sys.platform != "emscripten":
        return subprocess.run(
            command,
            text=True,
            capture_output=True,
            check=False,
            cwd=cwd,
            env=env,
            timeout=timeout,
        )

    import js
    from pyjs import run_sync

    # The worker has its own virtual checkout and package search path.
    setup = f"import sys; sys.argv = {['-c', *arguments]!r}\n"
    if cwd is not None:
        setup += f"import os; os.chdir({str(cwd)!r})\n"
    if env is not None:
        setup += f"import os; os.environ.clear(); os.environ.update({env!r})\n"
        if env.get("PYTHONPATH"):
            setup += "sys.path[:0] = os.environ['PYTHONPATH'].split(os.pathsep)\n"
    if ignore_warnings:
        setup += "import warnings; warnings.simplefilter('ignore')\n"
    result = json.loads(run_sync(js.freshPython(setup, script)))
    return subprocess.CompletedProcess(command, **result)
