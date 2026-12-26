"""Collect outcomes of trusted, explicitly selected QVR files in one release."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import didactic.api as dx
import torch

from quivers.dsl import parse
from quivers.dsl.ast_nodes import QiecComputationDecl
from quivers.dsl.literate.tangle import read_module_text
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.execution import run_named
from quivers.qiec.types import BOOL, COMPLEX, INT, REAL, STRING
from quivers.testing import check_module, load_program, run_test, settings_of
from tests.cli.release_values.fixtures import fixture_root
from tests.cli.release_values.records import difference, encode

_SCALARS = (
    (BOOL, "Bool"),
    (INT, "Int"),
    (REAL, "Real"),
    (COMPLEX, "Complex"),
    (STRING, "String"),
)


class Job(dx.Model):
    """One release's copy of the named files and where to write observations."""

    root: str
    files: tuple[str, ...]
    output: str


def observe(path: Path) -> dict[str, str]:
    """Run the module's tests and its own closed, pure scalar definitions."""
    base = fixture_root(path)
    flat = load_program(path, roots=(base,) if base is not None else None)
    checked = check_module(flat, str(path))
    statements = parse(read_module_text(path), str(path)).statements
    written = {s.name for s in statements if isinstance(s, QiecComputationDecl)}
    scalars = [
        (item.name, label)
        for item in checked.checked.computations
        if item.name in written
        and not item.telescope
        and not item.parameters
        and item.type.effects == EMPTY_ROW
        for kind, label in _SCALARS
        if item.type.result == kind
    ]
    count = len(checked.parsed.tests) + len(scalars)
    if not 1 <= count <= 32:
        raise ValueError(f"{path}: expected 1 to 32 outcomes, found {count}")
    observed = {}
    for test in checked.parsed.tests:
        settings = settings_of(test)
        if settings.cases > 100 or settings.limit > 10_000 or settings.fuel > 1_000_000:
            raise ValueError(f"{path}: {test.name} exceeds the test budget")
        result = run_test(checked, test)
        if result.status != "passed" or not result.cases:
            raise ValueError(f"{path}: {test.name} {result.status}: {result.message}")
        key = f"{result.kind} {result.subject!r} {result.name!r}"
        observed[key] = encode(
            (
                settings.model_dump_json(),
                result.numbers,
                result.cases,
                result.exhaustive,
                len(result.expectations),
            ),
            {},
        )
    for name, label in scalars:
        value = run_named(checked.checked, name, fuel=10_000, record_trace=False).value
        observed[f"define {name} : {label}"] = encode(value, {})
    if len(observed) != count:
        raise ValueError(f"{path}: duplicate outcome names")
    return observed


def collect(job: Job) -> None:
    """Read a bounded list from the staged release, with no implicit discovery."""
    root = Path(job.root).resolve(strict=True)
    if not 1 <= len(set(job.files)) == len(job.files) <= 4:
        raise ValueError("expected one to four distinct outcome files")
    records = {}
    for file in job.files:
        path = (root / file).resolve(strict=True)
        if (
            not path.is_relative_to(root)
            or str(path.relative_to(root)) != file
            or not file.endswith((".qvr", ".qvr.md"))
        ):
            raise ValueError(f"invalid outcome file: {file}")
        records[file] = observe(path)
    Path(job.output).write_text(json.dumps(records, indent=2))


def discrepancies(
    before: dict[str, dict[str, str]],
    after: dict[str, dict[str, str]],
    *,
    tolerance: float,
) -> list[str]:
    """Compare outcomes by declaration, independently of declaration order."""
    issues = []
    for file in sorted(before.keys() | after.keys()):
        left, right = before.get(file, {}), after.get(file, {})
        for name in sorted(left.keys() | right.keys()):
            if name not in left or name not in right:
                issues.append(
                    f"{file}: {name} {'added' if name in right else 'removed'}"
                )
            elif problem := difference(left[name], right[name], tolerance=tolerance):
                issues.append(f"{file}: {name}: {problem}")
    return issues


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    collect(Job.model_validate_json(Path(sys.argv[1]).read_text()))
