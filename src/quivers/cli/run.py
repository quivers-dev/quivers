"""``qvr run``: execute one entry point of a checked module.

An entry point is a ``define`` computation or a ``program``; both are
invoked through [`invoke_entry`][quivers.qiec.entries.invoke_entry], which
the REPL's ``:run`` and a Python caller share, so an entry validates its
arguments, selects its providers, traces, and fails with the same codes
however it is reached.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import cast

from quivers.cli._targets import interpret_target, parse_target, search_roots
from quivers.dsl import Compiler, ParseError
from quivers.dsl.modules import ModuleError
from quivers.qiec import (
    ExecutionDiagnostic,
    ExecutionFailure,
    RuntimeConfiguration,
    entry_points,
    invoke_entry,
    load_runtime_configuration,
    parse_bindings,
    render_entry,
)
from quivers.incremental.fits import FitCache
from quivers.incremental.store import StoreError
from quivers.qiec.entries import HostValue, json_value
from quivers.qiec.holes import HoleError, refuse_holes
from quivers.qiec.serialization import JsonValue
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.names import MODULE_SEPARATOR


def _argument(text: str) -> object:
    """Read one positional value argument.

    Parameters
    ----------
    text : str
        The argument as typed.

    Returns
    -------
    object
        The host value.

    Raises
    ------
    ValueError
        If the text is not JSON.
    """
    try:
        return json_value(json.loads(text))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"invalid JSON value argument {text!r}: {error.msg}"
        ) from error


def _emit_failure(
    diagnostic: ExecutionDiagnostic,
    *,
    json_output: bool,
) -> int:
    """Report a failed invocation.

    Parameters
    ----------
    diagnostic : ExecutionDiagnostic
        The failure.
    json_output : bool
        Whether to write JSON to standard output rather than a line to
        standard error.

    Returns
    -------
    int
        The exit status, always 1.
    """
    if json_output:
        sys.stdout.write(
            json.dumps({"ok": False, "diagnostics": [diagnostic.to_data()]}, indent=2)
            + "\n"
        )
    else:
        origin = diagnostic.origin
        location = ""
        if origin is not None and origin.file:
            location = origin.file
            if origin.line is not None:
                location += f":{origin.line}:{origin.column or 0}"
            location += ": "
        sys.stderr.write(
            f"{location}{diagnostic.severity}[{diagnostic.code}]: "
            f"{diagnostic.message}\n"
        )
    return 1


def main(args: object) -> int:
    """Execute parsed argparse ``run`` arguments.

    Parameters
    ----------
    args : object
        The parsed arguments: the file, the entry name, its positional
        arguments, and the options.

    Returns
    -------
    int
        The exit status: 0 on success, 1 on any failure.
    """

    target = parse_target(str(getattr(args, "file")))
    path = Path(target.text)
    json_output = bool(getattr(args, "json", False))
    computation = getattr(args, "computation", None)
    positional: list[str] = [str(item) for item in getattr(args, "arguments", ()) or ()]
    if target.entry is not None:
        # ``module:entry`` names the entry, so the next word is an argument.
        if computation is not None:
            positional.insert(0, str(computation))
        computation = target.entry
    name = str(computation) if computation is not None else ""
    try:
        flat = interpret_target(target, search_roots(getattr(args, "root", None)))
        compiler = Compiler(flat.module, module_name=path.stem, file_path=str(path))
        module = compiler.qiec_module
        if module is None:
            raise ExecutionFailure(
                ExecutionDiagnostic(
                    code="qiec-run-module",
                    message=f"{path} contains no executable entry points",
                    computation=name,
                )
            )
        if computation is None or bool(getattr(args, "list", False)):
            # A root module's entries are its own declarations; an imported
            # module's are listed by running that module.
            points = tuple(
                point
                for point in entry_points(module)
                if MODULE_SEPARATOR not in point.name
            )
            if json_output:
                sys.stdout.write(
                    json.dumps(
                        {
                            "ok": True,
                            "entries": [
                                json.loads(point.model_dump_json()) for point in points
                            ],
                        },
                        indent=2,
                    )
                    + "\n"
                )
            else:
                for point in points:
                    sys.stdout.write(render_entry(point) + "\n")
            return 0
        around_holes = bool(getattr(args, "holes", False))
        if not around_holes:
            try:
                refuse_holes(module, action="qvr run")
            except HoleError as error:
                raise ExecutionFailure(
                    ExecutionDiagnostic(
                        code=error.code,
                        message=f"{error}; pass --holes to run a computation "
                        "around them on the reference machine",
                        computation=name,
                    )
                ) from error
        elif bool(getattr(args, "cache", False)):
            raise ValueError(
                "--cache stores reproducible runs, and a run around typed holes "
                "is not one; drop --cache or fill the holes"
            )
        runtime_path = getattr(args, "runtime", None)
        runtime = (
            load_runtime_configuration(runtime_path)
            if runtime_path
            else RuntimeConfiguration()
        )
        arguments = cast(
            tuple[HostValue, ...], tuple(_argument(item) for item in positional)
        )
        data = parse_bindings(tuple(getattr(args, "data", ()) or ()))
        sites = parse_bindings(tuple(getattr(args, "site", ()) or ()))
        fuel = getattr(args, "fuel", None)
        if fuel is not None and fuel <= 0:
            raise ValueError("--fuel must be a positive number of steps")
        seed = getattr(args, "seed", None)
        numbers = NumberDomain.exact() if bool(getattr(args, "exact", False)) else None
        static_arguments = tuple(getattr(args, "static", ()) or ())
        if bool(getattr(args, "cache", False)):
            cached = FitCache.for_project(path).run(
                module,
                name,
                arguments,
                data=data,
                sites=sites,
                static_arguments=static_arguments,
                runtime=runtime,
                fuel=fuel,
                seed=int(seed) if seed is not None else None,
                numbers=numbers,
            )
            if not isinstance(cached.payload, dict):
                raise ValueError(f"cached run {cached.key} is not a run record")
            payload = cached.payload
        else:
            run = invoke_entry(
                module,
                name,
                arguments,
                data=data,
                sites=sites,
                static_arguments=static_arguments,
                runtime=runtime,
                fuel=fuel,
                seed=int(seed) if seed is not None else None,
                numbers=numbers,
            )
            payload = cast(dict[str, JsonValue], json.loads(json.dumps(run.to_data())))
    except ExecutionFailure as error:
        return _emit_failure(error.diagnostic, json_output=json_output)
    except ParseError as error:
        return _emit_failure(
            ExecutionDiagnostic(code="parse", message=str(error), computation=name),
            json_output=json_output,
        )
    except ModuleError as error:
        return _emit_failure(
            ExecutionDiagnostic(code=error.code, message=str(error), computation=name),
            json_output=json_output,
        )
    except StoreError as error:
        return _emit_failure(
            ExecutionDiagnostic(
                code="qiec-run-cache", message=str(error), computation=name
            ),
            json_output=json_output,
        )
    except (OSError, ValueError, KeyError) as error:
        return _emit_failure(
            ExecutionDiagnostic(
                code="qiec-run-config", message=str(error), computation=name
            ),
            json_output=json_output,
        )
    except Exception as error:
        return _emit_failure(
            ExecutionDiagnostic(code="compile", message=str(error), computation=name),
            json_output=json_output,
        )

    if json_output:
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        value = payload["value"]
        shown = value if isinstance(value, str) and numbers is not None else repr(value)
        if isinstance(value, dict) and isinstance(
            indeterminate := value.get("indeterminate"), dict
        ):
            holes = indeterminate.get("holes")
            needed = indeterminate.get("needed")
            shown = (
                f"indeterminate, stopped where {needed} is needed"
                if needed is not None
                else "indeterminate, holding "
                + ", ".join(str(hole) for hole in holes or ())
            )
        line = f"{name} = {shown} : {payload['result_type']}"
        if "log_joint" in payload:
            line += f"  log_joint = {payload['log_joint']!r}"
        sys.stdout.write(line + "\n")
        trace = payload.get("trace", [])
        if bool(getattr(args, "trace", False)) and isinstance(trace, list):
            for event in trace:
                if isinstance(event, dict):
                    sys.stderr.write(
                        f"trace[{event['sequence']}] {event['event']} "
                        f"{json.dumps(event['detail'], sort_keys=True)}\n"
                    )
    return 0


__all__ = []
