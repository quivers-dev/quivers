"""The external tools the transpile tests run emitted programs through.

A test that needs a language's own compiler or interpreter names it
here, and a missing tool is a failure that says what to install rather
than a skipped test: the fast CI job installs every tool named below,
and a local checkout is expected to match it.
"""

from __future__ import annotations

import json
from pathlib import Path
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
    if sys.platform == "emscripten" and name == "python":
        return name
    if sys.platform == "emscripten" and name in {"scheme", "julia", "jags", "node"}:
        from tests.transpile._docker import _external

        if _external("panproto-test-languages"):
            return name
    return shutil.which(name)


def run_tool(argv, **kwargs):
    """Run the actual target compiler using the API available on this host."""
    if sys.platform == "emscripten" and argv[0] == "stanc":
        from tests.transpile._stanc import compile_stan

        return compile_stan(argv, **kwargs)
    if sys.platform == "emscripten":
        if argv == ["python", "-c", "import ast, sys; ast.parse(sys.stdin.read())"]:
            import ast

            ast.parse(kwargs["input"].decode())
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        if argv == [
            "python",
            "-c",
            "import sys; compile(sys.stdin.buffer.read(), '<qvr>', 'exec')",
        ]:
            try:
                compile(kwargs["input"], "<qvr>", "exec", dont_inherit=True)
            except SyntaxError as error:
                import traceback

                result = subprocess.CompletedProcess(
                    argv,
                    1,
                    b"",
                    "".join(traceback.format_exception_only(error)).encode(),
                )
                if kwargs.get("check"):
                    result.check_returncode()
                return result
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        if argv[0] in {"scheme", "julia", "jags", "node"}:
            return _language(argv, **kwargs)
    return subprocess.run(argv, **kwargs)


def _language(
    argv, *, capture_output, check=False, text=False, timeout=120, input=None, cwd=None
):
    """Stage only the emitted program and its data for a foreign interpreter."""
    from tests.transpile._docker import _measure_target

    if not capture_output:
        raise ValueError("The language probe needs captured outputs")
    tool, *args = argv
    files = {}
    if "-e" not in args and not (tool == "node" and args == ["-"]):
        path = (Path(cwd or ".") / args[-1]).resolve()
        args[-1] = path.name
        files[path.name] = path.read_text()
        if tool == "jags":
            # The JAGS command file names data, model and CODA output files.
            files[path.name] = files[path.name].replace(str(path.parent) + "/", "/io/")
            for sibling in path.parent.iterdir():
                if (
                    sibling != path
                    and sibling.is_file()
                    and sibling.name in files[path.name]
                ):
                    files[sibling.name] = sibling.read_text()
    result = json.loads(
        _measure_target(
            {
                "image": "languages",
                "tool": tool,
                "args": args,
                "files": files,
                "input": input.decode() if isinstance(input, bytes) else input,
                "timeout": timeout,
            }
        )
    )
    for name, data in result.pop("files").items():
        if tool != "jags" or name != Path(name).name or name in {"", ".", ".."}:
            raise ValueError("Unexpected interpreter output")
        (path.parent / name).write_text(data)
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
