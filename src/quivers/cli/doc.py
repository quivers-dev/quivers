"""``qvr doc``: render the public interface of modules.

Each named module (a ``.qvr`` file or a dotted module path) is loaded with
the modules it imports and checked, and its interface, the names an
importer of it sees, is rendered: one Markdown section per module, or the
interface artifacts as JSON. A private declaration never appears; a
re-exported name says which module defines it.

The Markdown is itself literate QVR: each ``example "title":`` block of a
doc comment becomes a ```` ```qvr example ```` fence, so a document that
imports and opens the module runs the examples it shows.
"""

from __future__ import annotations

import json
import sys

from quivers.cli._targets import interpret_target, parse_target, search_roots
from quivers.dsl import ParseError
from quivers.dsl.modules import (
    FlatProgram,
    InterfaceEntry,
    ModuleError,
    ModuleIdentity,
    ModuleInterface,
    module_display,
)
from quivers.dsl.parser.scopes import CONSTRUCTOR_KINDS
from quivers.dsl.parser.testing import EXAMPLE_HEAD


def signature_text(signature: str) -> str:
    """A declaring line as an interface shows it.

    Parameters
    ----------
    signature : str
        The declaring source line.

    Returns
    -------
    str
        The line without its ``export`` keyword and without the ``=`` that
        opens a body.
    """
    text = signature.strip().removeprefix("export ").strip()
    return text.removesuffix("=").rstrip() if text.endswith("=") else text


def doc_markdown(docs: tuple[str, ...]) -> list[str]:
    """A doc comment as Markdown, its examples as example fences.

    Parameters
    ----------
    docs : tuple[str, ...]
        The doc-comment lines, indentation kept.

    Returns
    -------
    list[str]
        The prose lines as written, and each ``example "title":`` block as
        a line naming the example followed by a ```` ```qvr example ````
        fence of its dedented steps, which carries the example's option
        block when it has one.
    """
    out: list[str] = []
    position = 0
    while position < len(docs):
        text = docs[position]
        head = EXAMPLE_HEAD.match(text)
        position += 1
        if head is None:
            out.append(text)
            continue
        depth = len(head.group("indent"))
        body: list[str] = []
        while position < len(docs):
            candidate = docs[position]
            if candidate.strip() and len(candidate) - len(candidate.lstrip()) <= depth:
                break
            body.append(candidate)
            position += 1
        while body and not body[-1].strip():
            body.pop()
        steps = [line for line in body if line.strip()]
        margin = min(len(line) - len(line.lstrip()) for line in steps) if steps else 0
        title = head.group("title")[1:-1]
        options = head.group("options")
        if out and out[-1].strip():
            out.append("")
        out.extend(
            [
                f"Example: {title}.",
                "",
                "```qvr example" + (f" {options}" if options else ""),
                *(line[margin:] for line in body),
                "```",
                "",
            ]
        )
    while out and not out[-1].strip():
        out.pop()
    return out


def _kinds(entry: InterfaceEntry) -> str:
    return ", ".join(kind.replace("_", " ") for kind in entry.kinds)


def _signature_lines(entry: InterfaceEntry) -> list[str]:
    return [
        f"`{signature_text(line)}`"
        for line in entry.signature.splitlines()
        if line.strip()
    ]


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
        entry per public name: its kinds, its declaring lines, the names
        declared with it (a family's constructors, say), its doc comment
        with its examples as example fences, and the defining module of a
        re-exported name.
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
    heads = set(interface.names())
    members: dict[str, list[InterfaceEntry]] = {}
    for entry in interface.entries:
        if entry.declared_with in heads:
            members.setdefault(entry.declared_with, []).append(entry)
    for entry in interface.entries:
        if entry.declared_with in heads:
            continue
        kinds = _kinds(entry)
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
        signature = _signature_lines(entry)
        for line in signature:
            lines.extend([line, ""])
        declared = members.get(entry.name, [])
        if declared:
            constructors = all(
                CONSTRUCTOR_KINDS.issuperset(member.kinds) for member in declared
            )
            lines.append("Constructors:" if constructors else "Declares:")
            lines.append("")
            for member in declared:
                own = [
                    line for line in _signature_lines(member) if line not in signature
                ]
                kinds = "" if constructors else f" ({_kinds(member)})"
                lines.append(
                    f"- `{member.name}`{kinds}" + (": " + "; ".join(own) if own else "")
                )
            lines.append("")
        if entry.docs:
            lines.extend([*doc_markdown(entry.docs), ""])
        for member in declared:
            if member.docs and member.docs != entry.docs:
                lines.extend([f"`{member.name}`:", "", *doc_markdown(member.docs), ""])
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


__all__: list[str] = []
