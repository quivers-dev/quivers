"""``qvr doc``: render the public interface of modules.

Each named module (a ``.qvr`` file or a dotted module path) is loaded with
the modules it imports and checked, and its interface, the names an
importer of it sees, is rendered: one Markdown section per module, or the
interface artifacts as JSON. A private declaration never appears; a
re-exported name says which module defines it.
"""

from __future__ import annotations

import json
import sys

from quivers.cli._targets import interpret_target, parse_target, search_roots
from quivers.dsl import ParseError
from quivers.dsl.modules import (
    FlatProgram,
    ModuleError,
    ModuleIdentity,
    ModuleInterface,
    module_display,
)


def render_interface(interface: ModuleInterface) -> str:
    """One module's public interface as Markdown.

    Parameters
    ----------
    interface : ModuleInterface
        The interface.

    Returns
    -------
    str
        A section headed by the module path, with its imports and one
        entry per public name: its kinds, its declaring lines, its doc
        comment, and the defining module of a re-exported name.
    """
    lines = [f"# module {module_display(interface.identity)}", ""]
    if interface.dependencies:
        lines.append(
            "Imports: "
            + ", ".join(
                f"`{module_display(item)}`"
                for item in dict.fromkeys(interface.dependencies)
            )
        )
        lines.append("")
    if not interface.entries:
        lines.append("This module exports nothing.")
        lines.append("")
        return "\n".join(lines)
    for entry in interface.entries:
        kinds = ", ".join(entry.kinds)
        lines.append(f"## `{entry.name}`" + (f" ({kinds})" if kinds else ""))
        lines.append("")
        if interface.is_reexport(entry):
            lines.append(
                f"Re-exported from `{module_display(entry.origin)}`"
                + (
                    f", where it is `{entry.origin_name}`"
                    if entry.origin_name != entry.name
                    else ""
                )
                + "."
            )
            lines.append("")
        if entry.signature:
            lines.extend(["```qvr", entry.signature, "```", ""])
        if entry.docs:
            lines.extend([*entry.docs, ""])
    return "\n".join(lines)


def _interfaces(flat: FlatProgram, *, imports: bool) -> tuple[ModuleInterface, ...]:
    if not imports:
        return (flat.root_interface,)
    ordered: dict[ModuleIdentity, ModuleInterface] = {flat.root: flat.root_interface}
    for interface in flat.interfaces:
        ordered.setdefault(interface.identity, interface)
    return tuple(ordered.values())


def main(args: object) -> int:
    """Run ``qvr doc``.

    Parameters
    ----------
    args : object
        The parsed arguments: the modules, ``--root``, ``--format``, and
        ``--imports``.

    Returns
    -------
    int
        0 when every module rendered; 1 when one failed to load or resolve.
    """
    roots = search_roots(getattr(args, "root", None))
    as_json = getattr(args, "format", "markdown") == "json"
    imports = bool(getattr(args, "imports", False))
    rendered: list[str] = []
    artifacts: list[object] = []
    failed = False
    for text in getattr(args, "modules", ()):
        target = parse_target(str(text))
        try:
            flat = interpret_target(target, roots)
        except ModuleError as error:
            sys.stderr.write(error.diagnostic.render() + "\n")
            failed = True
            continue
        except (ParseError, OSError, ValueError) as error:
            sys.stderr.write(f"{text}: error: {error}\n")
            failed = True
            continue
        for interface in _interfaces(flat, imports=imports):
            if as_json:
                artifacts.append(json.loads(interface.to_artifact()))
            else:
                rendered.append(render_interface(interface))
    if as_json:
        sys.stdout.write(json.dumps(artifacts, indent=2) + "\n")
    else:
        sys.stdout.write("\n".join(rendered))
    return 1 if failed else 0


__all__ = ["main", "render_interface"]
