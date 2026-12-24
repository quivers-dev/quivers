"""Run real pytest in the same browser interpreter that loaded Quivers."""

import json
import os
from pathlib import Path
import sys

os.chdir("/repo")
Path("src").mkdir(exist_ok=True)
os.symlink("/lib/python3.14/site-packages/quivers", "src/quivers")
# Expose the installed, verified parser snapshots to source-tree checks too.
vcs = Path("grammars/qvr/vcs")
vcs.mkdir(parents=True, exist_ok=True)
for name in ("parsers", ".panproto"):
    packaged = Path("src/quivers/cli/migrations/_grammar_vcs") / name
    if packaged.is_dir() and not (vcs / name).exists():
        (vcs / name).symlink_to(packaged.absolute(), target_is_directory=True)
    elif name == "parsers" and packaged.is_dir():
        # Tracked README files already created the parent directories.
        # Mount the verified sources without duplicating the parser archive.
        for source in packaged.glob("*/source/src"):
            local = vcs / name / source.relative_to(packaged)
            local.parent.mkdir(exist_ok=True, parents=True)
            local.symlink_to(source.absolute(), target_is_directory=True)
sys.path.insert(0, "/repo")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
# The hosted runner provisions the assigned external comparisons.
os.environ["QUIVERS_SKIP_DOCKER"] = "1"
os.environ["QVR_GALLERY_DIAGNOSTICS"] = "1"
sys.dont_write_bytecode = True
import pytest  # noqa: E402  # pytest is in the unpacked test dependencies.


def event(*record):
    print("\nQVRTEST " + json.dumps(record), file=sys.__stdout__, flush=True)


class Results:
    def __init__(self, selected):
        self.selected = None if selected is None else set(selected)

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        if self.selected is None:
            return
        kept, dropped = [], []
        for item in items:
            (kept if item.nodeid in self.selected else dropped).append(item)
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept

    def pytest_collectstart(self, collector):
        if isinstance(collector, pytest.Module):
            event("file", collector.nodeid)

    def pytest_collectreport(self, report):
        if report.failed or report.skipped:
            event(
                "collection",
                report.nodeid,
                report.outcome,
                str(report.longrepr)[-2000:],
            )

    def pytest_collection_finish(self, session):
        event("count", len(session.items))
        for i in range(0, len(session.items), 100):
            event("items", [it.nodeid for it in session.items[i : i + 100]])

    def pytest_runtest_logstart(self, nodeid):
        event("start", nodeid)

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or not report.passed:
            detail = str(report.longrepr)[-1800:] if report.longrepr else ""
            if report.failed:
                # A nonzero CLI status often has its explanation on stderr.
                for title, output in report.sections:
                    if output:
                        detail += f"\n{title}\n{output[-1200:]}"
            event(
                report.when,
                report.nodeid,
                report.outcome,
                detail,
            )


def run(args):
    from tqdm import tqdm

    # This CPython build runs on one worker thread.
    tqdm.monitor_interval = 0
    request = json.loads(args)
    options = request["args"]
    if any(
        arg.startswith("tests/cli/test_migration_hash_invariance.py") for arg in options
    ):
        # A fatal native abort bypasses pytest's failure report. Trace just
        # the per-file call so the last document survives in the worker log.
        from quivers.incremental.migration_gate import _check_one

        def document(code, offset):
            print(
                "Migration input",
                sys._getframe(1).f_locals["name"],
                file=sys.__stdout__,
                flush=True,
            )

        monitor = sys.monitoring
        tool = monitor.PROFILER_ID
        monitor.use_tool_id(tool, "migration corpus")
        monitor.register_callback(tool, monitor.events.PY_START, document)
        monitor.set_local_events(tool, _check_one.__code__, monitor.events.PY_START)
    timings = any(arg.startswith("tests/benchmarks/parity") for arg in options)
    if timings:
        os.environ["QUIVERS_PARITY_CI"] = "1"
        os.environ["QUIVERS_PARITY_PROGRESS"] = "1"
        os.environ["QUIVERS_PARITY_REPORT"] = "/tmp/qvr-parity"
    status = int(
        pytest.main(
            [
                "-p",
                "no:faulthandler",
                "--capture=sys",
                "--continue-on-collection-errors",
                *([] if "no:terminal" in options else ["-q", "--tb=short"]),
                *options,
            ],
            plugins=[Results(request["selected"])],
        )
    )
    if timings:
        report = Path("/tmp/qvr-parity/parity.json")
        if report.exists():
            data = json.loads(report.read_bytes())
            event("machine", data["machine"])
            for case in data["cases"]:
                event("timing", case)
    event("exit", status)
    return status
