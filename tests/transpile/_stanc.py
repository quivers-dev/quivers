"""Invoke the same release of stanc3 via its browser API."""

import argparse
import json
from pathlib import Path
import subprocess


def compile_stan(
    argv, *, input=None, text=False, check=False, timeout=None, capture_output
):
    """Translate the CLI flags used by the syntax tests, preserving diagnostics."""
    import js

    if not capture_output:
        raise ValueError("browser compiler calls must capture their output")
    flags = argparse.ArgumentParser(allow_abbrev=False)
    flags.add_argument("file")
    flags.add_argument("--info", action="store_true")
    flags.add_argument("--print-cpp", action="store_true")
    flags.add_argument("--o", type=Path)
    flags.add_argument("--name")
    args = flags.parse_args(argv[1:])
    source = input if args.file == "-" else Path(args.file).read_bytes()
    if isinstance(source, bytes):
        source = source.decode()
    options = ["info"] if args.info else []
    reply = json.loads(
        js.compileStan(args.name or "model", source, json.dumps(options))
    )
    errors = reply.get("errors") or []
    warnings = reply.get("warnings") or []
    output = "" if errors else reply["result"]
    if args.o and not errors:
        args.o.write_text(output)
    diagnostics = "\n".join([*warnings, *errors])
    result = subprocess.CompletedProcess(
        argv,
        int(bool(errors)),
        output if text else output.encode(),
        diagnostics if text else diagnostics.encode(),
    )
    if check:
        result.check_returncode()
    return result
