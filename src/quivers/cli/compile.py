"""Compile public computations of a file or package to WebAssembly."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import replace
from pathlib import Path
import re
import sys

from quivers.cli._targets import interpret_target, parse_target, search_roots
from quivers.dsl.loading import lower_flat_to_qiec
from quivers.targets.artifact import ITERATIVE
from quivers.targets.wasm import Export, compile_wasm


def _export(text: str) -> Export:
    """Split export names from specialization assignments.

    Parameters
    ----------
    text
        The argument to one --export option.

    Returns
    -------
    Export
        Request whose terms will be checked against the QIEC telescope.

    Raises
    ------
    ValueError
        The request lacks a computation name or has malformed delimiters.
    """
    text, separator, suffix = text.partition(":")
    mode, assignment, count = suffix.partition("=")
    if (separator and not mode) or (
        assignment and (mode not in ITERATIVE or not count.isdecimal())
    ):
        raise ValueError("expected :mode or :iterative_mode=steps")
    match = re.fullmatch(r"(?:(\w+)=)?([^\s:=\[\],]+)(?:\[(.+)\])?", text)
    if not match:
        raise ValueError(f"expected [alias=]name[n=64,...], got {text!r}")
    alias, name, terms = match.groups()
    return Export(
        name,
        tuple(t.strip() for t in terms.split(",")) if terms else (),
        alias,
        mode=mode or "auto",
        steps=int(count) if count else 1,
    )


def _compile(args: Namespace) -> None:
    """Resolve public names through the root interface and compile the graph.

    Parameters
    ----------
    args
        Parsed command options.

    Raises
    ------
    ValueError
        An export is missing, private, or outside the target profile.
    """
    target = parse_target(args.file)
    if target.entry is not None:
        raise ValueError("select entries with --export")
    flat = interpret_target(target, search_roots(args.root))
    public = flat.interface(flat.root).names()
    requests = tuple(_export(s) for s in args.export)
    free = set(args.unconstrained)
    missing = free.difference(req.alias or req.name for req in requests)
    if missing:
        raise ValueError(f"unknown export for --unconstrained: {sorted(missing)}")
    nuts = {req.alias or req.name for req in requests if req.mode == "nuts"}
    warmup = {}
    for option in args.warmup:
        name, _, count = option.partition("=")
        if name not in nuts or not count.isdecimal() or name in warmup:
            raise ValueError("--warmup requires NAME=COUNT once per NUTS export")
        warmup[name] = int(count)
    masses = {}
    for option in args.mass_matrix:
        name, _, mass = option.partition("=")
        if (
            name not in nuts
            or name in masses
            or mass not in ("identity", "diagonal", "dense")
        ):
            raise ValueError(
                "--mass-matrix requires NAME=identity, NAME=diagonal or NAME=dense once per NUTS export"
            )
        masses[name] = mass
    windowed = set(args.windowed)
    if windowed - warmup.keys():
        raise ValueError("--windowed needs --warmup on the same NUTS export")
    requests = tuple(
        replace(
            req,
            unconstrained=(req.alias or req.name) in free,
            mass_matrix=masses.get(req.alias or req.name, "diagonal"),
            warmup=warmup.get(req.alias or req.name, 0),
            adaptation="windowed" if (req.alias or req.name) in windowed else "single",
        )
        for req in requests
    )
    for req in requests:
        if req.name not in public:
            raise ValueError(
                f"{req.name!r} is not a public declaration in {target.text}"
            )
    module = lower_flat_to_qiec(
        flat, module_name=Path(target.text).stem, file_path=target.text
    )
    artifact = compile_wasm(module, requests, max_memory=args.max_memory)
    artifact.write(Path(args.out))


def main(args: Namespace) -> int:
    """Check all requested entries before creating files.

    Parameters
    ----------
    args
        Parsed compile options.

    Returns
    -------
    int
        Zero on success, one on a compilation or output failure.
    """
    try:
        _compile(args)
    except Exception as exc:  # noqa: BLE001
        print(f"qvr compile: {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = []
