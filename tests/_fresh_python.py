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
    inputs: tuple[Path, ...] = (),
    outputs: tuple[str, ...] = (),
    module: bool = False,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    options = ["-W", "ignore"] if ignore_warnings else []
    flag = "-m" if module else "-c"
    command = [sys.executable, *options, flag, script, *arguments]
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
    if module:
        setup += "import runpy\n"
        script = f"runpy.run_module({script!r}, run_name='__main__', alter_sys=True)"
    if inputs:
        setup += "from pathlib import Path\n"
        for root in inputs:
            if root.is_dir():
                setup += f"Path({str(root.resolve())!r}).mkdir(parents=True, exist_ok=True)\n"
            paths = root.rglob("*") if root.is_dir() else [root]
            for path in paths:
                if path.is_dir():
                    setup += f"Path({str(path.resolve())!r}).mkdir(parents=True, exist_ok=True)\n"
                elif path.is_symlink() and path.readlink().is_absolute():
                    # The verified HEAD export links to fixtures mounted at
                    # the same paths in every worker, including parser history.
                    setup += (
                        f"p = Path({str(path.absolute())!r})\n"
                        "p.parent.mkdir(parents=True, exist_ok=True)\n"
                        f"p.symlink_to({str(path.readlink())!r})\n"
                    )
                elif path.is_file():
                    setup += (
                        f"p = Path({str(path.resolve())!r})\n"
                        "p.parent.mkdir(parents=True, exist_ok=True)\n"
                        f"p.write_bytes({path.read_bytes()!r})\n"
                    )
    if cwd is not None:
        setup += f"import os; os.makedirs({str(cwd)!r}, exist_ok=True)\n"
        setup += f"os.chdir({str(cwd)!r})\n"
    if env is not None:
        setup += f"import os; os.environ.clear(); os.environ.update({env!r})\n"
        if env.get("PYTHONPATH"):
            setup += "sys.path[:0] = os.environ['PYTHONPATH'].split(os.pathsep)\n"
    if ignore_warnings:
        setup += "import warnings; warnings.simplefilter('ignore')\n"
    result = json.loads(
        run_sync(js.freshPython(setup, script, json.dumps(outputs), timeout or 0))
    )
    for name, text in result.pop("files").items():
        if name not in outputs:
            raise ValueError(f"Unexpected interpreter output {name}")
        ((cwd or Path.cwd()) / name).write_text(text)
    return subprocess.CompletedProcess(command, **result)
