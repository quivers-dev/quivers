"""The lexicon tree and atproto's schema evolution rules.

Each lexicon lives at ``lexicons/<nsid with dots as slashes>.json``. A
published NSID names one schema that evolves: the Lexicon specification lets
a later version add optional fields and change descriptions, and forbids
every change that would make a valid record invalid or an invalid record
valid. `evolution_problems` states those rules over two documents. Both
``publish.py`` (against the published schema record) and ``check.py
evolution`` (against a git revision) apply them, and the tests apply them to
mutated copies.

It needs only the standard library, so CI can run it before installing
anything::

    python tools/lexicons/evolution.py --against origin/main
    python tools/lexicons/evolution.py --baseline DIR

compares every lexicon of the working tree with its version at a git revision
(``lexicons/`` at that revision) or in a directory, and fails on any change
the rules forbid. A lexicon absent from the baseline is new and free to take
any shape; a lexicon removed from the tree breaks the rules, since a
published NSID stays resolvable.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

type Json = (
    str | int | float | bool | None | list[Json] | tuple[Json, ...] | dict[str, Json]
)
"""A JSON value."""

type Document = dict[str, Json]
"""A lexicon document."""

ROOT = Path(__file__).resolve().parents[2] / "lexicons"
"""The repository's lexicon tree."""

DOMAIN = "quivers.dev"
"""The domain whose subdomains the Quivers NSID authorities are."""

SIZE_LIMITS = (
    "maxLength",
    "minLength",
    "maxGraphemes",
    "minGraphemes",
    "minimum",
    "maximum",
    "maxSize",
)
"""The constraints a published field's limits are fixed by."""

FIXED_CONSTRAINTS = ("format", "enum", "const", "accept", "closed", "key")
"""Further constraints that change which values are valid, so they never change."""

_ADVICE = (
    "a published lexicon may only add optional fields and change descriptions; "
    "declare a new NSID for this change"
)


def lexicon_file(root: Path, nsid: str) -> Path:
    """The file a lexicon lives in.

    Parameters
    ----------
    root : Path
        The lexicon tree.
    nsid : str
        The NSID.

    Returns
    -------
    Path
        ``<root>/<nsid with dots as slashes>.json``.
    """
    return root.joinpath(*nsid.split(".")).with_suffix(".json")


def read_tree(root: Path) -> dict[str, Document]:
    """Every lexicon of a tree, by NSID.

    Parameters
    ----------
    root : Path
        The lexicon tree.

    Returns
    -------
    dict[str, Document]
        The documents by the NSID their path names.

    Raises
    ------
    ValueError
        If a document's ``id`` differs from the NSID its path names.
    """
    found: dict[str, Document] = {}
    for path in sorted(root.rglob("*.json")):
        nsid = ".".join(path.relative_to(root).with_suffix("").parts)
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("id") != nsid:
            raise ValueError(f"{path} must declare the id {nsid}")
        found[nsid] = document
    return found


def authority(nsid: str) -> str:
    """The NSID authority: every segment but the name.

    Parameters
    ----------
    nsid : str
        The NSID.

    Returns
    -------
    str
        For ``dev.quivers.package.version``, ``dev.quivers.package``.
    """
    return nsid.rpartition(".")[0]


def txt_name(nsid_authority: str) -> str:
    """The DNS name of an authority's ``_lexicon`` TXT record.

    Parameters
    ----------
    nsid_authority : str
        An NSID authority, such as ``dev.quivers.package``.

    Returns
    -------
    str
        ``_lexicon.`` followed by the authority's segments reversed, such as
        ``_lexicon.package.quivers.dev``.
    """
    return "_lexicon." + ".".join(reversed(nsid_authority.split(".")))


def _objects(node: Json, where: str) -> Iterator[tuple[str, Mapping[str, Json]]]:
    """Every typed definition in a lexicon, with a path naming it.

    Parameters
    ----------
    node : Json
        A definition or a part of one.
    where : str
        Its path.

    Returns
    -------
    Iterator[tuple[str, Mapping[str, Json]]]
        Each node carrying a ``type``, and its path.
    """
    if not isinstance(node, dict):
        return
    if isinstance(node.get("type"), str):
        yield where, node
    for key, value in node.items():
        if key in ("properties",) and isinstance(value, dict):
            for name, child in value.items():
                yield from _objects(child, f"{where}.{name}")
        elif key in ("items", "record") and isinstance(value, dict):
            yield from _objects(value, f"{where}.{key}")


def _definitions(document: Document) -> Mapping[str, Json]:
    defs = document.get("defs", {})
    if not isinstance(defs, dict):
        raise ValueError(f"{document.get('id')}: defs must be an object")
    return defs


def _nodes(document: Document) -> dict[str, Mapping[str, Json]]:
    nodes: dict[str, Mapping[str, Json]] = {}
    for name, definition in _definitions(document).items():
        nodes.update(_objects(definition, f"#{name}"))
    return nodes


def _required(node: Mapping[str, Json]) -> set[str]:
    required = node.get("required", [])
    return (
        {item for item in required if isinstance(item, str)}
        if isinstance(required, list | tuple)
        else set()
    )


def _closed_refs(node: Mapping[str, Json]) -> tuple[str, ...]:
    refs = node.get("refs", [])
    return tuple(str(item) for item in refs) if isinstance(refs, list | tuple) else ()


def evolution_problems(old: Document, new: Document) -> tuple[str, ...]:
    """Every way a lexicon breaks atproto's evolution rules against its earlier version.

    The rules: no definition or field removed (a rename is a removal and an
    addition); no type changed, including the target of a reference; no field
    made required or optional; no size limit added, removed, or changed; no
    format, enum, const, closed-union member list, or record key changed. New
    optional fields, new definitions, descriptions, and ``knownValues`` may
    change.

    Parameters
    ----------
    old : Document
        The published (or earlier) document.
    new : Document
        The candidate document.

    Returns
    -------
    tuple[str, ...]
        One message per broken rule, each naming the rule and advising a new
        NSID; empty when the change is allowed.
    """
    nsid = str(new.get("id"))
    problems: list[str] = []

    def problem(where: str, rule: str) -> None:
        problems.append(f"{nsid}{where}: {rule}; {_ADVICE}")

    if old.get("id") != new.get("id"):
        problem("", f"the id changed from {old.get('id')}")
    before, after = _nodes(old), _nodes(new)
    for where, node in before.items():
        changed = after.get(where)
        if changed is None:
            problem(where, "a definition or field was removed or renamed")
            continue
        if node.get("type") != changed.get("type"):
            problem(
                where,
                f"its type changed from {node.get('type')} to {changed.get('type')}",
            )
            continue
        if node.get("ref") != changed.get("ref"):
            problem(
                where,
                f"its reference changed from {node.get('ref')} to {changed.get('ref')}",
            )
        for limit in SIZE_LIMITS:
            if node.get(limit) != changed.get(limit):
                problem(
                    where,
                    f"its size limit {limit} changed from {node.get(limit)} to "
                    f"{changed.get(limit)}",
                )
        for constraint in FIXED_CONSTRAINTS:
            if node.get(constraint) != changed.get(constraint):
                problem(where, f"its {constraint} changed")
        if (
            node.get("type") == "union"
            and (node.get("closed") is True or changed.get("closed") is True)
            and _closed_refs(node) != _closed_refs(changed)
        ):
            problem(where, "a closed union's members changed")
        added = _required(changed) - _required(node)
        removed = _required(node) - _required(changed)
        if added:
            problem(where, "fields became required: " + ", ".join(sorted(added)))
        if removed:
            problem(
                where, "fields stopped being required: " + ", ".join(sorted(removed))
            )
    return tuple(problems)


def tree_at(revision: str, *, repository: Path) -> dict[str, Document]:
    """The lexicon tree at a git revision.

    Parameters
    ----------
    revision : str
        Any git revision.
    repository : Path
        The git working tree.

    Returns
    -------
    dict[str, Document]
        The lexicons under ``lexicons/`` at the revision, by NSID; empty when
        the revision has no ``lexicons/`` tree.

    Raises
    ------
    ValueError
        If the revision does not exist or a document's id disagrees with its
        path.
    """
    if sys.platform == "emscripten":
        committed = repository / "releases" / "HEAD" / "lexicons"
        if revision != "HEAD" or not committed.is_dir():
            raise ValueError(f"No committed lexicon snapshot for {revision}")
        return read_tree(committed)
    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", revision, "--", "lexicons"],
        cwd=repository,
        capture_output=True,
        text=True,
    )
    if listed.returncode != 0:
        raise ValueError(f"git cannot read {revision}: {listed.stderr.strip()}")
    found: dict[str, Document] = {}
    for path in listed.stdout.splitlines():
        if not path.endswith(".json"):
            continue
        nsid = ".".join(Path(path).relative_to("lexicons").with_suffix("").parts)
        shown = subprocess.run(
            ["git", "show", f"{revision}:{path}"],
            cwd=repository,
            capture_output=True,
            text=True,
            check=True,
        )
        document = json.loads(shown.stdout)
        if document.get("id") != nsid:
            raise ValueError(f"{revision}:{path} must declare the id {nsid}")
        found[nsid] = document
    return found


def evolution_report(
    baseline: dict[str, Document], tree: dict[str, Document]
) -> tuple[str, ...]:
    """Every evolution rule a tree breaks against a baseline tree.

    Parameters
    ----------
    baseline : dict[str, Document]
        The earlier lexicons by NSID.
    tree : dict[str, Document]
        The candidate lexicons by NSID.

    Returns
    -------
    tuple[str, ...]
        The broken rules; a lexicon removed from the tree is one, since a
        published NSID stays resolvable.
    """
    problems: list[str] = []
    for nsid, old in sorted(baseline.items()):
        new = tree.get(nsid)
        if new is None:
            problems.append(f"{nsid}: the lexicon was removed; a published NSID stays")
            continue
        problems.extend(evolution_problems(old, new))
    return tuple(problems)


def main(argv: Sequence[str] | None = None) -> int:
    """Check the working tree's lexicons against a baseline.

    Parameters
    ----------
    argv : Sequence[str] | None
        The arguments; ``sys.argv[1:]`` when ``None``.

    Returns
    -------
    int
        0 when every rule holds, 1 when one is broken or the baseline cannot
        be read.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="the lexicon tree")
    base = parser.add_mutually_exclusive_group(required=True)
    base.add_argument("--against", metavar="REV", help="a git revision")
    base.add_argument("--baseline", type=Path, metavar="DIR", help="a lexicon tree")
    arguments = parser.parse_args(argv)
    tree = read_tree(arguments.root)
    try:
        baseline = (
            read_tree(arguments.baseline)
            if arguments.baseline is not None
            else tree_at(arguments.against, repository=arguments.root.parent)
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    problems = evolution_report(baseline, tree)
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if not problems:
        print(f"{len(tree)} lexicons keep the evolution rules against {len(baseline)}")
    return 1 if problems else 0


__all__ = [
    "DOMAIN",
    "Document",
    "FIXED_CONSTRAINTS",
    "Json",
    "ROOT",
    "SIZE_LIMITS",
    "authority",
    "evolution_problems",
    "evolution_report",
    "lexicon_file",
    "main",
    "read_tree",
    "tree_at",
    "txt_name",
]

if __name__ == "__main__":
    sys.exit(main())
