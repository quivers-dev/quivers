"""``qvr hash``: content identities of checked QVR source.

For each file, ``qvr hash`` prints the core hash of every checked QIEC
declaration ([`module_hashes`][quivers.qiec.content_hash.module_hashes]), the
module digest, the alpha-normalized source hash of every top-level statement
and the hash of the exact bytes, both keyed by the grammar's panproto commit
([`identify`][quivers.incremental.identity.identify]), and the program digest
a fit is keyed by.

``--normal-form KIND:NAME`` prints the canonical core form a declaration's
hash digests, and ``--check-migrations`` runs the migration-invariance gate
([`check_migration_invariance`][quivers.incremental.migration_gate.check_migration_invariance]).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from quivers.dsl.qiec_tooling import qiec_module_name
from quivers.incremental.identity import IdentityError, check_source, identify
from quivers.incremental.migration_gate import (
    CORPUS_ROOTS,
    check_migration_invariance,
    corpus_files,
)
from quivers.qiec.content_hash import (
    ContentHashError,
    DeclarationKind,
    ModuleContent,
)
from quivers.qiec.serialization import JsonValue
from quivers.qiec.structures import STRUCTURE_KINDS

_KINDS: tuple[DeclarationKind, ...] = (
    "family",
    "effect",
    "handler",
    "computation",
    "entry",
    "distribution",
    "bijector",
    "instance",
    "index-sort",
    *STRUCTURE_KINDS,
)


def _kind(text: str) -> DeclarationKind:
    """Read a declaration kind.

    Parameters
    ----------
    text : str
        The kind as typed.

    Returns
    -------
    DeclarationKind
        The kind.

    Raises
    ------
    ValueError
        If the text names no declaration kind.
    """
    for kind in _KINDS:
        if kind == text:
            return kind
    raise ValueError(
        f"unknown declaration kind {text!r}; choose from {', '.join(_KINDS)}"
    )


def _identify_file(path: Path) -> dict[str, JsonValue]:
    """Every identity of one file, as JSON data.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    dict[str, JsonValue]
        The file, its module, program, and source digests, its declarations,
        and its statements.

    Raises
    ------
    IdentityError
        If the file does not parse or check.
    ContentHashError
        If the checked module holds a value with no core form.
    OSError
        If the file cannot be read.
    """
    identity = identify(
        path.read_bytes(),
        module_name=qiec_module_name(path),
        file_path=str(path),
        roots=(path.parent,),
    )
    return {
        "file": str(path),
        "module": identity.core.module,
        "program": identity.digest,
        "source": {
            "grammar": identity.source.grammar,
            "digest": identity.source.digest,
        },
        "declarations": [
            {
                "kind": declaration.kind,
                "name": declaration.name,
                "hash": declaration.hash,
                "names": [name for name in declaration.names],
            }
            for declaration in identity.core.declarations
        ],
        "statements": [
            {
                "kind": statement.kind,
                "names": [name for name in statement.names],
                "hash": statement.hash,
            }
            for statement in identity.statements
        ],
    }


def _render(record: dict[str, JsonValue]) -> str:
    """Render one file's identities for a terminal.

    Parameters
    ----------
    record : dict[str, JsonValue]
        The data `_identify_file` returned.

    Returns
    -------
    str
        One line per digest, declaration, and statement.
    """
    source = record["source"]
    declarations = record["declarations"]
    statements = record["statements"]
    assert isinstance(source, dict)
    assert isinstance(declarations, list) and isinstance(statements, list)
    lines = [
        str(record["file"]),
        f"  module   {record['module']}",
        f"  program  {record['program']}",
        f"  source   {source['digest']}  (grammar {source['grammar']})",
    ]
    for item in declarations:
        assert isinstance(item, dict)
        lines.append(f"  {item['kind']:<12} {item['hash']}  {item['name']}")
    for item in statements:
        assert isinstance(item, dict)
        names = item["names"]
        assert isinstance(names, list)
        listed = ", ".join(str(name) for name in names) or "-"
        lines.append(f"  statement    {item['hash']}  {item['kind']} {listed}")
    return "\n".join(lines)


def _normal_form(path: Path, target: str) -> str:
    """The canonical core form of one declaration of a file.

    Parameters
    ----------
    path : Path
        The file.
    target : str
        ``KIND:NAME``.

    Returns
    -------
    str
        The canonical JSON of the declaration's component, indented.

    Raises
    ------
    ValueError
        If ``target`` is malformed.
    KeyError
        If the file has no such declaration.
    IdentityError
        If the file does not check.
    """
    kind, separator, name = target.partition(":")
    if not separator or not name:
        raise ValueError(f"--normal-form takes KIND:NAME, got {target!r}")
    module = check_source(
        path.read_bytes(),
        module_name=qiec_module_name(path),
        file_path=str(path),
        roots=(path.parent,),
    )
    text = ModuleContent(module).normal_form(_kind(kind), name)
    return json.dumps(json.loads(text), indent=2, ensure_ascii=False)


def _check_migrations(paths: list[str], *, json_output: bool) -> int:
    """Run the migration-invariance gate and report it.

    Parameters
    ----------
    paths : list[str]
        Files or directories; the corpus roots when empty.
    json_output : bool
        Whether to print JSON.

    Returns
    -------
    int
        0 when every syntactic hop preserved every core hash, 1 otherwise.
    """
    files = corpus_files(tuple(paths) if paths else CORPUS_ROOTS)
    report = check_migration_invariance(files)
    if json_output:
        sys.stdout.write(
            json.dumps(json.loads(report.model_dump_json()), indent=2) + "\n"
        )
    else:
        for line in report.summary_lines():
            sys.stdout.write(line + "\n")
    return 0 if report.ok else 1


def main(args: argparse.Namespace) -> int:
    """Run ``qvr hash`` on parsed arguments.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: the files, ``--json``, ``--normal-form``, and
        ``--check-migrations``.

    Returns
    -------
    int
        0 on success, 1 when a file fails to check or the gate fails, 2 on a
        usage error.
    """
    files = [str(item) for item in getattr(args, "files", [])]
    json_output = bool(getattr(args, "json", False))
    if bool(getattr(args, "check_migrations", False)):
        return _check_migrations(files, json_output=json_output)
    if not files:
        sys.stderr.write("qvr hash: give at least one .qvr file\n")
        return 2
    target = getattr(args, "normal_form", None)
    if target is not None:
        if len(files) != 1:
            sys.stderr.write("qvr hash: --normal-form takes exactly one file\n")
            return 2
        try:
            sys.stdout.write(_normal_form(Path(files[0]), str(target)) + "\n")
        except (
            ValueError,
            KeyError,
            IdentityError,
            ContentHashError,
            OSError,
        ) as error:
            sys.stderr.write(f"qvr hash: {error}\n")
            return 1
        return 0
    records: list[JsonValue] = []
    status = 0
    for file in files:
        try:
            records.append(_identify_file(Path(file)))
        except (IdentityError, ContentHashError, OSError) as error:
            sys.stderr.write(f"qvr hash: {error}\n")
            status = 1
    if json_output:
        sys.stdout.write(json.dumps(records, indent=2) + "\n")
    else:
        rendered = [_render(record) for record in records if isinstance(record, dict)]
        sys.stdout.write("\n\n".join(rendered) + "\n")
    return status


__all__: list[str] = []
