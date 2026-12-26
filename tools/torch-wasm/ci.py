"""Use the native verification assignments for isolated offline Chromium runs."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque

from report import compare

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tools.verification import Suite, find_job, test_file  # noqa: E402


def browser_suite() -> Suite:
    """Use native ownership rules, with a smaller budget per serial worker."""
    suite = Suite.load()
    # Native jobs use xdist. Each Chromium job runs one interpreter at a
    # time. Set the budget before the planner computes its first placement.
    for part in suite.parts.values():
        units = suite.durations.get(part.name, {}).get("units", {})
        part.jobs = max(part.jobs, math.ceil(sum(units.values()) / 1800))
    return suite


def plan(destination: Path) -> None:
    """Collect native tests with their actual markers, including slow tests."""
    import pytest

    suite = browser_suite()
    jobs: dict[str, list[str]] = defaultdict(list)

    compilers = set()

    class Inventory:
        def pytest_collectreport(self, report):
            if report.failed or report.skipped:
                print(report.longrepr, file=sys.stderr)

        def pytest_collection_finish(self, session):
            for item in session.items:
                markers = frozenset(m.name for m in item.iter_markers())
                job = suite.owner(item.nodeid, markers)
                jobs[job].append(item.nodeid)
                if "parser_compiler" in getattr(item, "fixturenames", ()):
                    compilers.add(job)

    rc = pytest.main(
        ["tests", "--runslow", "--collect-only", "-p", "no:terminal"],
        plugins=[Inventory()],
    )
    nodes = [n for group in jobs.values() for n in group]
    if rc or not nodes or len(set(nodes)) != len(nodes):
        raise SystemExit(f"Invalid native collection ({rc}, {len(nodes)} tests)")
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {
        "jobs": dict(sorted(jobs.items())),
        "skips": suite.patterns("skips", "reasons"),
    }
    (destination / "plan.json").write_text(json.dumps(manifest))
    from tests.transpile._container import SCRIPTS

    matrix = []
    for i, name in enumerate(sorted(jobs), 1):
        part, _ = find_job(suite, name)
        targets = [tag for tag in part.images if tag in SCRIPTS]
        if part.tools == "languages":
            targets.append("languages")
        if name in compilers:
            targets.append("emcc")
        images = " ".join(targets)
        matrix.append({"index": i, "name": name, "oracles": images})

    # Exercise both wasm32 memory limits and the linked grammar parsers
    # early. Interleave the other shards so no family blocks the rest.
    def priority(job):
        _, shard = find_job(suite, job["name"])
        nodes = jobs[job["name"]]
        files = {test_file(node) for node in nodes}
        parser = shard == 1 and "tests/cli/test_migration_hash_invariance.py" in files
        return not (parser or files & _MEMORY_CASES), shard, -len(nodes)

    matrix.sort(key=priority)
    print(f"{len(nodes)} native tests in {len(jobs)} jobs")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print("matrix=" + json.dumps(matrix), file=output)


_MEMORY_CASES = {
    "tests/benchmarks/parity/test_spectral.py",
    "tests/benchmarks/parity/test_ode.py",
    "tests/relation_engine/test_memory.py",
}


def batches(nodes):
    """Keep files together and periodically retire the worker's linear memory."""
    groups = defaultdict(list)
    for node in nodes:
        groups[test_file(node)].append(node)
    # A gallery package can migrate and interpret a whole dependency graph.
    # Run the gallery fits and schema extractions in fresh workers, after
    # the short cases, so they can use the balance of the job clock.
    gallery = [
        groups.pop(path)
        for path in ("tests/test_program_theory.py", "tests/test_gallery_sweep.py")
        if path in groups
    ]
    batch = []
    for path, group in groups.items():
        # Give whole-corpus transpilation and high-watermark tensor tests
        # fresh address spaces and independent clocks. Keep each file intact.
        if (
            path == "tests/transpile/test_support_matrix_docs.py"
            or path in _MEMORY_CASES
        ):
            if batch:
                yield batch
                batch = []
            yield group
            continue
        if batch and len(batch) + len(group) > 1800:
            yield batch
            batch = []
        batch.extend(group)
    if batch:
        yield batch
    yield from gallery


def worker_budget(remaining: int, pending: int) -> int:
    """Reserve time for later workers, letting the last fit use the balance."""
    return min(remaining, 5400) if pending > 1 else remaining


def run(bundle: Path, results: Path, index: int) -> None:
    """Keep partial results when one worker fails or exhausts its time budget."""
    plan = json.loads((bundle / "plan.json").read_bytes())
    jobs = plan["jobs"]
    collect = index == 0
    if collect:
        name = "collection"
        nodes = [n for group in jobs.values() for n in group]
    else:
        name = list(jobs)[index - 1]
        nodes = jobs[name]
    results.mkdir(parents=True, exist_ok=True)
    # Leave time for downloading the bundle, starting Docker and uploading
    # partial reports inside the five-hour job. Never retry a started test.
    deadline = time.monotonic() + 260 * 60
    pending = deque([nodes] if collect else batches(nodes))
    i = 0
    while pending:
        seconds = worker_budget(int(deadline - time.monotonic()), len(pending))
        if seconds < 60:
            print("Execution budget exhausted. Outstanding tests remain unresolved.")
            break
        batch = pending.popleft()
        log = results / f"{index}-{i}.log"
        cmd = [
            "node",
            HERE / "suite.mjs",
            bundle / "runtime",
            bundle / "suite",
            "--runslow",
            "-p",
            "no:terminal",
        ]
        env = os.environ.copy()
        env["QVR_BROWSER_TIMEOUT"] = str(seconds - 30)
        if collect:
            cmd.extend(["--collect-only", "tests"])
        else:
            selection = results / "selection.json"
            selection.write_text(json.dumps(batch))
            env["QVR_WASM_SELECTION"] = str(selection)
            paths = sorted({test_file(n) for n in batch})
            if all(
                path in _MEMORY_CASES or path.startswith("tests/benchmarks/parity/")
                for path in paths
            ):
                env["QVR_WASM_MEASUREMENT"] = "1"
            cmd.extend(paths)
        print(f"{name}, batch {i + 1}, {len(batch)} tests", flush=True)
        with log.open("w") as output:
            try:
                proc = subprocess.run(
                    cmd,
                    env=env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=seconds,
                    check=False,
                )
                status = proc.returncode
            except subprocess.TimeoutExpired:
                status = 124
        report = compare(set(batch), log)
        report.update(job=index, status=status)
        log.with_suffix(".json").write_text(json.dumps(report))
        print(
            f"Exit {status}, {len(report['passed'])} passed, "
            f"{len(report['failures'])} failed, {len(report['skipped'])} skipped",
            flush=True,
        )
        if report["exit"] is None:
            print(log.read_text()[-1500:])
            if collect and not report["complete_collection_log"]:
                raise SystemExit("Browser stopped before it could collect the suite")
            # Keep the crash report intact. A new process can still test
            # the remaining IDs, provided collection finished and at least
            # one test started. No progress means no restart.
            remaining = set(report["unstarted"])
            if (
                not collect
                and report["complete_collection_log"]
                and not report["missing"]
                and not report["browser_only"]
                and 0 < len(remaining) < len(batch)
            ):
                pending.append([n for n in batch if n in remaining])
        i += 1
        for key in (
            "collection_issues",
            "missing",
            "browser_only",
            "failures",
            "interrupted",
        ):
            if report[key]:
                print(
                    f"{key} ({len(report[key])}): {list(report[key])[:5]}", flush=True
                )
    if not collect:
        (results / "selection.json").unlink(missing_ok=True)


def summarize(plan_path: Path, results: Path, only: int | None = None) -> bool:
    """Check each job and its expected IDs independently of the matrix status."""
    plan = json.loads(plan_path.read_bytes())
    jobs = list(plan["jobs"].items())
    all_nodes = {n for _, nodes in jobs for n in nodes}
    reports = defaultdict(list)
    for file in results.glob("*-*.json"):
        report = json.loads(file.read_bytes())
        reports[report["job"]].append(report)
    expected = set(range(len(jobs) + 1)) if only is None else {only}
    success = set(reports) == expected
    failures = Counter()
    lines = [
        "| Job | Expected | Browser passes | External comparisons passed | Failed | Skipped | Unresolved | Complete |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for index, (name, nodes) in enumerate([("collection", all_nodes), *jobs]):
        if index not in expected:
            continue
        parts = reports[index]
        passed, failed, skipped = set(), set(), set()
        comparisons = set()
        ok = bool(parts) if index else len(parts) == 1
        for part in parts:
            ok &= (
                part["complete_collection_log"]
                and part["status"] == part["exit"] == 0
                and not any(
                    part[k]
                    for k in (
                        "collection_issues",
                        "missing",
                        "browser_only",
                        "interrupted",
                        "failures",
                    )
                )
            )
            if index == 0:
                ok &= part["browser"] == len(all_nodes)
                continue
            ok &= not part["unstarted"]
            ids = [*part["passed"], *part["failures"], *part["skipped"]]
            ok &= len(set(ids)) == len(ids) and not (
                set(ids) & (passed | failed | skipped)
            )
            comparisons.update(part["comparisons"])
            passed.update(part["passed"])
            failed.update(part["failures"])
            skipped.update(part["skipped"])
            for _, reason in part["skipped"].values():
                ok &= any(s in reason for s in plan["skips"])
        unresolved = set(nodes) - passed - failed - skipped
        if index:
            ok &= passed | failed | skipped == set(nodes)
        ok &= comparisons <= set(nodes)
        failures.update(test_file(n) for n in failed)
        success &= ok
        pending = len(unresolved) if index else "—"
        lines.append(
            f"| {name} | {len(nodes)} | {len(passed - comparisons)} | "
            f"{len(passed & comparisons)} | {len(failed)} | "
            f"{len(skipped)} | {pending} | {'yes' if ok else 'no'} |"
        )
    if failures:
        lines.extend(["", "### Failures by test file", ""])
        lines.extend(
            f"- `{file}` ({count})" for file, count in failures.most_common(30)
        )
    print("\n".join(lines))
    return success


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "plan":
        plan(Path(args[0]))
    elif command == "run":
        bundle, results, index = Path(args[0]), Path(args[1]), int(args[2])
        run(bundle, results, index)
        # Collection discrepancies must fail the final gate while leaving
        # the bundle available to diagnose the other tests.
        if index:
            sys.exit(not summarize(bundle / "plan.json", results, index))
    elif command == "summarize":
        sys.exit(not summarize(Path(args[0]), Path(args[1])))
    else:
        raise SystemExit(command)
