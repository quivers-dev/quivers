"""Compare a native pytest collection with a browser suite run by node ID."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


def native_items(path: Path) -> set[str]:
    lines = path.read_text().splitlines()
    ids = {line for line in lines if line.startswith("tests/") and "::" in line}
    if (
        not lines
        or not re.match(rf"^{len(ids)} tests collected in ", lines[-1])
        or not ids
    ):
        raise ValueError(
            "Need a complete, uncolored pytest -q --collect-only tests log"
        )
    return ids


def compare(native: set[str], browser: Path) -> dict:
    collected = set()
    started = set()
    passed = set()
    failures = {}
    comparisons = {}
    machine = None
    timings = []
    skipped = {}
    collection = {}
    count = None
    exitstatus = None
    with browser.open() as run:
        for line in run:
            _, marker, data = line.partition("QVRTEST ")
            if not marker:
                continue
            kind, node, *rest = json.loads(data)
            if kind == "machine":
                machine = node
            elif kind == "timing":
                timings.append(node)
            elif kind == "comparison":
                comparisons.setdefault(node, []).append(rest[0])
            elif kind == "collection":
                collection[node] = rest
            elif kind == "count":
                if count is not None:
                    raise ValueError("Expected one browser invocation per log")
                count = node
            elif kind == "items":
                collected.update(node)
            elif kind == "start":
                started.add(node)
            elif kind == "exit":
                exitstatus = node
            elif kind in ("setup", "call", "teardown"):
                status, detail = rest
                if status == "failed":
                    failures.setdefault(node, []).append([kind, detail])
                elif status == "skipped":
                    skipped[node] = [kind, detail]
                elif kind == "call" and status == "passed":
                    passed.add(node)
    passed.difference_update(failures, skipped)
    missing = native - collected
    unfinished = started - passed - failures.keys() - skipped.keys()
    return {
        "native": len(native),
        "comparisons": comparisons,
        "machine": machine,
        "timings": timings,
        "browser": len(collected),
        "complete_collection_log": count == len(collected),
        "exit": exitstatus,
        "missing_by_file": dict(
            Counter(item.partition("::")[0] for item in sorted(missing))
        ),
        "missing": sorted(missing),
        "browser_only": sorted(collected - native),
        "collection_issues": collection,
        "unstarted": sorted(collected - started),
        "interrupted": sorted(unfinished),
        "failures": failures,
        "skipped": skipped,
        "passed": sorted(passed),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("browser", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    report = compare(native_items(args.native), args.browser)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {k: len(v) if isinstance(v, (dict, list)) else v for k, v in report.items()}
        )
    )
    incomplete = (
        not report["complete_collection_log"]
        or report["exit"] != 0
        or report["collection_issues"]
        or report["browser_only"]
        or report["missing"]
        or report["failures"]
        or report["skipped"]
        or report["interrupted"]
        or (not args.collect_only and report["unstarted"])
    )
    return int(bool(incomplete))


if __name__ == "__main__":
    raise SystemExit(main())
