"""Resolve document requests against checked QVR plans and stored evidence."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from quivers._document_evidence import (
    RUN_FORMAT,
    EvidenceError,
    Projection,
    _dependency,
    canonical,
    digest,
    matches_file_pin,
    project,
    read_archive,
    requests,
    write_atomic,
)
from quivers.dsl.compiler import CompileError
from quivers.dsl.modules import ModuleError
from quivers.dsl.parser import ParseError
from quivers.experiments.data import read_pinned_bytes
from quivers.experiments.errors import ExperimentError
from quivers.experiments.plan import ExperimentPlan, plan_experiment, read_files
from quivers.experiments.records import read_run
from quivers.incremental.store import ArtifactStore, StoreError

_PLAN_ERRORS = (CompileError, ModuleError, ParseError, ValueError, OSError)


def _checked_point(plan, request, ref):
    point = next((item for item in plan.points if item.index == request.point), None)
    if point is None or point.hash != ref.point:
        raise EvidenceError(
            request.line,
            request.column,
            "evidence-stale",
            "the pinned run does not match the current checked experiment point",
        )


def _inputs(plan):
    # Read bytes and verify pins without dispatching a data decoder or provider.
    for item in read_files(plan):
        read_pinned_bytes(
            Path(item.path),
            item.pin,
            origin=plan.file,
            line=item.line,
            column=item.column,
        )


def verify_document(
    document: Path,
    *,
    source: str | None = None,
    roots: tuple[str | Path, ...] | None = None,
    store: ArtifactStore | None = None,
) -> tuple[dict[str, Projection], tuple[EvidenceError, ...]]:
    """Check exact point identity, inputs, and projections without running anything."""
    values, problems, _ = _inspect(document, source=source, roots=roots, store=store)
    return values, problems


def _inspect(document, *, source=None, roots=None, store=None, exporting=False):
    values: dict[str, Projection] = {}
    problems: list[EvidenceError] = []
    plans: dict[tuple[Path, str], ExperimentPlan] = {}
    records = {}
    document = document.resolve()
    try:
        for request in requests(
            document.read_bytes().decode() if source is None else source
        ):
            try:
                module = (
                    document
                    if request.module is None
                    else _dependency(document.parent, request.module)
                )
                if (
                    source is not None
                    and module == document
                    and (
                        not document.exists()
                        or document.read_bytes().decode() != source
                    )
                ):
                    raise EvidenceError(
                        request.line,
                        request.column,
                        "evidence-unsaved",
                        "save the module to check its current experiment point",
                    )
                key = (module, request.experiment)
                if key not in plans:
                    plan = plan_experiment(
                        module, request.experiment, roots=roots, locked=True
                    )
                    _inputs(plan)
                    plans[key] = plan
                plan = plans[key]
                record_key = (module, request.module, request.run)
                if record_key not in records:
                    archive = document.parent / "evidence" / f"{request.run}.json"
                    if archive.exists() or (archive.parent.is_dir() and not exporting):
                        records[record_key] = read_archive(document, request)
                    else:
                        artifacts = (
                            store
                            if store is not None
                            else ArtifactStore.for_project(module)
                        )
                        records[record_key] = read_run(artifacts, request.run)
                record, ref = records[record_key]
                _checked_point(plan, request, ref)
                values[request.anchor] = project(record, ref, request)
            except EvidenceError as error:
                problems.append(error)
            except ExperimentError as error:
                code = {
                    "experiment-data-read": "evidence-missing",
                    "experiment-data-pin": "evidence-stale",
                }.get(
                    error.code,
                    error.code
                    if error.code.startswith("evidence-")
                    else "evidence-plan",
                )
                problems.append(
                    EvidenceError(request.line, request.column, code, str(error))
                )
            except StoreError as error:
                problems.append(
                    EvidenceError(
                        request.line, request.column, "evidence-corrupt", str(error)
                    )
                )
            except _PLAN_ERRORS as error:
                problems.append(
                    EvidenceError(
                        request.line, request.column, "evidence-plan", str(error)
                    )
                )
    except EvidenceError as error:
        problems.append(error)
    return values, tuple(problems), plans


def export_evidence(
    document: Path,
    *,
    roots: tuple[str | Path, ...] | None = None,
    store: ArtifactStore | None = None,
) -> None:
    """Export verified runs and project-local source and data pins for offline rendering."""
    _, problems, plans = _inspect(document, roots=roots, store=store, exporting=True)
    if problems:
        raise problems[0]
    root = document.resolve().parent
    exports = {}
    for request in requests(document.read_bytes().decode()):
        module_ref = request.module
        if module_ref is None and document.name.endswith(".qvr.md"):
            module_ref = document.name
        if module_ref is None:
            raise EvidenceError(
                request.line,
                request.column,
                "evidence-request",
                "offline export requires an explicit module path",
            )
        if (
            request.run in exports
            or (root / "evidence" / f"{request.run}.json").is_file()
        ):
            continue
        module = _dependency(root, module_ref)
        plan = plans[module, request.experiment]
        artifacts = store if store is not None else ArtifactStore.for_project(module)
        record, ref = read_run(artifacts, request.run)
        _checked_point(plan, request, ref)
        pinned = record["inputs"].get("portable_files")
        if pinned is None:
            raise EvidenceError(
                request.line,
                request.column,
                "evidence-missing",
                "run predates portable inputs; explicitly rerun the experiment",
            )
        files = {}
        for name, expected in pinned.items():
            try:
                path = _dependency(root, Path(module_ref).parent / name)
                current = matches_file_pin(path.read_bytes(), expected)
            except (OSError, ValueError) as error:
                raise EvidenceError(
                    request.line, request.column, "evidence-missing", str(error)
                ) from error
            if not current:
                raise EvidenceError(
                    request.line,
                    request.column,
                    "evidence-stale",
                    f"archived input {name!r} differs from the run",
                )
            files[path.relative_to(root).as_posix()] = expected
        payload = {
            "module": module_ref,
            "ref": asdict(ref),
            "record": record,
            "files": files,
        }
        exports[request.run] = (
            canonical(
                {
                    "format": RUN_FORMAT,
                    "payload": payload,
                    "digest": digest("qvr-run-export/v1", payload),
                }
            )
            + b"\n"
        )
    for key, payload in exports.items():
        write_atomic(root / "evidence" / f"{key}.json", payload)


__all__ = ["export_evidence", "verify_document"]
