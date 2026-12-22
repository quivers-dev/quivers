"""The external tools the transpile tests run emitted programs through.

A test that needs a language's own compiler or interpreter names it
here, and a missing tool is a failure that says what to install rather
than a skipped test: the fast CI job installs every tool named below,
and a local checkout is expected to match it.
"""

from __future__ import annotations

import shutil
import subprocess
import sys

#: How to install each tool, by the first name it is looked up under.
_INSTALL: dict[str, str] = {
    "scheme": "Chez Scheme (`brew install chezscheme` or `apt-get install chezscheme`)",
    "julia": "Julia (`brew install julia` or the julia-actions/setup-julia action)",
    "webppl": "WebPPL (`npm install -g webppl`)",
    "cc": "a C compiler (Xcode command line tools or `apt-get install build-essential`)",
    "jags": "JAGS (`brew install jags` or `apt-get install jags`)",
    "stanc": "stanc (the stanc3 release binary on PATH)",
    "node": "Node.js (`brew install node` or the actions/setup-node action)",
}


def find_tool(name: str) -> str | None:
    """Find an installed command or its browser compiler entry point."""
    if sys.platform == "emscripten" and name == "stanc":
        import js

        if hasattr(js, "stanc"):
            return name
    if sys.platform == "emscripten" and name == "scheme":
        from tests.transpile._docker import _external

        if _external("panproto-test-scheme"):
            return name
    return shutil.which(name)


def run_tool(argv, **kwargs):
    """Run the actual target compiler using the API available on this host."""
    if sys.platform == "emscripten" and argv[0] == "stanc":
        from tests.transpile._stanc import compile_stan

        return compile_stan(argv, **kwargs)
    if sys.platform == "emscripten" and argv[0] == "scheme":
        return _scheme(argv, **kwargs)
    return subprocess.run(argv, **kwargs)


def _scheme(argv, *, capture_output, check=False, text=False, timeout=120, input=None):
    """Run just the Church output through the same Chez Scheme interpreter."""
    import json
    from pathlib import Path

    from tests.transpile._docker import _measure_target

    if not capture_output or input or len(argv) != 3 or argv[1] != "--script":
        raise ValueError("Expected a captured Chez Scheme script without stdin")
    result = json.loads(
        _measure_target(
            {
                "image": "scheme",
                "source": Path(argv[2]).read_text(),
                "timeout": timeout,
            }
        )
    )
    if not text:
        for channel in ("stdout", "stderr"):
            result[channel] = result[channel].encode()
    completed = subprocess.CompletedProcess(argv, **result)
    if check:
        completed.check_returncode()
    return completed


def require_tool(*names: str) -> str:
    """The executable of a tool, looked up under the names it goes by.

    Parameters
    ----------
    *names : str
        The command names to try, in order.

    Returns
    -------
    str
        The path of the first name found on ``PATH``.

    Raises
    ------
    RuntimeError
        If none of the names is on ``PATH``, naming what to install.
    """
    for name in names:
        executable = find_tool(name)
        if executable is not None:
            return executable
    hint = _INSTALL.get(names[0], names[0])
    raise RuntimeError(
        f"the transpile tests need {hint}; none of {', '.join(names)} is on PATH"
    )


def require_scheme() -> str:
    """The Chez Scheme executable.

    Returns
    -------
    str
        The path of the interpreter, under whichever name it is installed.

    Raises
    ------
    RuntimeError
        If no Chez Scheme interpreter is on ``PATH``.
    """
    return require_tool("scheme", "chez", "petite", "chezscheme")


__all__ = ["find_tool", "require_scheme", "require_tool", "run_tool"]
