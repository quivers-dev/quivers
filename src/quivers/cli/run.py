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

from quivers.dsl.modules.elaborate import name_writer
from quivers.cli._module_cache import (
    CheckedTarget,
    checked_files,
    module_key,
    read_checked,
    write_checked,
)
from quivers.cli._project_cache import current_store
from quivers.cli._targets import (
    ProgramTarget,
    interpret_target,
    parse_target,
    search_roots,
)
from quivers.dsl import ParseError, check_flat_program
from quivers.dsl.modules.interpret import refuse_unfilled
from quivers.dsl.modules import ModuleError, module_display
from quivers.dsl.modules.sites import (
    SiteError,
    SiteTable,
    SiteTies,
    site_table,
    site_ties,
)
from quivers.qiec import (
    ExecutionDiagnostic,
    ExecutionFailure,
    entry_point,
    entry_points,
    invoke_entry,
    load_runtime_configuration,
    parse_bindings,
    render_entry,
)
from quivers.incremental.fits import FitCache
from quivers.incremental.store import StoreError
from quivers.qiec.content_hash import CoreJson, tagged_digest
from quivers.qiec.entries import HostValue, json_value
from quivers.qiec.module import QiecModule, instance_names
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


def _site_values(items: list[str]) -> dict[str, JsonValue]:
    """Read ``NAME=JSON`` site bindings as JSON values, keyed as written.

    Parameters
    ----------
    items : list[str]
        The bindings as typed.

    Returns
    -------
    dict[str, JsonValue]
        Each site key or path pattern with its JSON value.

    Raises
    ------
    ValueError
        If a binding is malformed (`parse_bindings` names it).
    """
    parse_bindings(tuple(items))
    values: dict[str, JsonValue] = {}
    for item in items:
        key, _, text = item.partition("=")
        values[key.strip()] = cast(JsonValue, json.loads(text))
    return values


def _replayed(path: str, table: SiteTable) -> dict[str, JsonValue]:
    """The site values of a stored run record, keyed by the current sites.

    The record's site table maps each value to a site identity, so a record
    stored before a module, a declaration, or a site was renamed still
    reads back onto the same sites.

    Parameters
    ----------
    path : str
        The run record, as ``qvr run --json`` writes it.
    table : SiteTable
        The current program's sites.

    Returns
    -------
    dict[str, JsonValue]
        The stored values by current site key.

    Raises
    ------
    OSError
        If the record cannot be read.
    ValueError
        If it is not JSON or carries no site table and values.
    SiteError
        If a stored site has no counterpart in the current program.
    """
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    stored = record.get("sites") if isinstance(record, dict) else None
    values = record.get("site_values") if isinstance(record, dict) else None
    if not isinstance(stored, dict) or not isinstance(values, dict):
        raise ValueError(f"{path} is not a run record with sites and site values")
    mapping = table.readdress(SiteTable.from_data(stored))
    return {
        mapping.get(key, key): cast(JsonValue, value) for key, value in values.items()
    }


def _program_sites(
    module: QiecModule,
    name: str,
    root: str,
    ties: SiteTies,
    written: list[str],
    replay: str | None,
) -> tuple[SiteTable | None, dict[str, JsonValue]]:
    """The site table of the entry run and the site values it is given.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The entry.
    root : str
        The root module's path, which addresses the root's declarations.
    ties : SiteTies
        The program's declared sharing.
    written : list[str]
        The ``--site`` bindings, by site key or path pattern.
    replay : str | None
        A run record whose site values to replay.

    Returns
    -------
    tuple[SiteTable | None, dict[str, JsonValue]]
        The table (``None`` for a computation) and the values by site key;
        a ``--site`` value wins over a replayed one.

    Raises
    ------
    ValueError
        If a binding is malformed, or a computation is given a record.
    SiteError
        If a key names no site or a stored site has no counterpart.
    """
    values = _site_values(written)
    if entry_point(module, name).kind != "program":
        if replay is not None:
            raise ValueError(f"{name!r} is not a program; only a program replays")
        return None, values
    table = site_table(module, name, root=root, ties=ties)
    resolved = table.resolve(values, allow_runtime_labels=True)
    if replay is not None:
        for key, value in _replayed(replay, table).items():
            resolved.setdefault(key, value)
    return table, resolved


def _data_identity(items: list[str]) -> str | None:
    """The content identity of a run's ``--data`` bindings.

    Parameters
    ----------
    items : list[str]
        The ``NAME=JSON`` bindings as typed, which `parse_bindings` has
        read.

    Returns
    -------
    str or None
        The digest of each name with its parsed JSON value, or None when
        the run has no data.
    """
    if not items:
        return None
    form: dict[str, CoreJson] = {}
    for item in items:
        name, _, text = item.partition("=")
        form[name.strip()] = cast(CoreJson, json.loads(text))
    return tagged_digest("run-data", form)


def _checked(
    target: ProgramTarget,
    path: Path,
    roots: tuple[Path, ...] | None,
    entry: str,
    data: dict[str, HostValue],
    data_identity: str | None,
) -> CheckedTarget | None:
    """The checked module a run of a target uses, from the project cache when kept.

    Parameters
    ----------
    target : ProgramTarget
        The parsed file or module argument.
    path : Path
        The argument as a path.
    roots : tuple[Path, ...] or None
        The ``--root`` directories.
    entry : str
        The entry the run names, or ``""``. A generated relation or
        string-graph member the module never writes is declared for it.
    data : dict[str, HostValue]
        The data the run binds, which the module is checked on.
    data_identity : str or None
        Their content identity (`_data_identity`), which keys the kept
        check.

    Returns
    -------
    CheckedTarget or None
        The checked module, its root's display path, and its site ties;
        ``None`` when the module has no checked entry points.

    Raises
    ------
    ModuleError
        With code ``hole-unfilled`` if the module needs a hole no link
        fills, or a module-layer code from the check.
    CompileError
        If the module is not accepted by `quivers.dsl.check_flat_program`.
    QiecDiagnosticError
        If its QIEC core does not check.
    """
    members = (entry,) if entry else ()
    current = current_store()
    key = (
        module_key(path, roots, current[1], "run", members, data_identity)
        if current is not None and target.is_file
        else None
    )
    if current is not None and key is not None:
        kept = read_checked(current[0], key)
        if kept is not None:
            return kept
    flat = interpret_target(target, roots)
    # a module runs only if it is accepted as every entry point accepts it
    refuse_unfilled(flat, str(path))
    module = check_flat_program(
        flat,
        module_name=flat.root_name,
        file_path=str(path),
        data=dict(data) if data else None,
        data_identity=data_identity,
        members=members,
    ).runtime
    if module is None:
        return None
    checked = CheckedTarget(
        module=module, root=module_display(flat.root), ties=site_ties(flat.module)
    )
    if current is not None and key is not None:
        write_checked(current[0], key, checked, checked_files(flat, path), path)
    return checked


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
        data_items = [str(item) for item in getattr(args, "data", ()) or ()]
        data = parse_bindings(tuple(data_items))
        checked = _checked(
            target,
            path,
            search_roots(getattr(args, "root", None)),
            name,
            data,
            _data_identity(data_items),
        )
        module = checked.module if checked is not None else None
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
                refuse_holes(
                    module,
                    action="qvr run",
                    write=name_writer(None),
                    names=instance_names(module),
                )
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
        # without a configuration file the entry runs under its own default
        # runtime, which serves the foreign handlers it reaches
        runtime = load_runtime_configuration(runtime_path) if runtime_path else None
        arguments = cast(
            tuple[HostValue, ...], tuple(_argument(item) for item in positional)
        )
        table, site_json = _program_sites(
            module,
            name,
            checked.root,
            checked.ties,
            list(getattr(args, "site", ()) or ()),
            getattr(args, "replay", None),
        )
        sites = {key: json_value(value) for key, value in site_json.items()}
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
        if table is not None:
            payload["sites"] = cast(JsonValue, table.to_data())
            payload["site_values"] = cast(JsonValue, site_json)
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
    except SiteError as error:
        return _emit_failure(
            ExecutionDiagnostic(
                code="qiec-run-site", message=str(error), computation=name
            ),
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
                + ", ".join(
                    str(hole) for hole in (holes if isinstance(holes, list) else [])
                )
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
