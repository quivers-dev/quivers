"""Exercise the verification plugin with Web Workers in place of execnet pipes."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest


class _Node:
    """The xdist scheduler sends indices into an independently collected suite."""

    def __init__(self, index):
        self.gateway = SimpleNamespace(id=f"worker{index}")
        self.indices = []
        self.shutting_down = False

    def send_runtest_some(self, indices):
        self.indices.extend(indices)

    def shutdown(self):
        self.shutting_down = True


def _exchange(value):
    import js
    from pyjs import run_sync

    return json.loads(run_sync(js.exchange(json.dumps(value))))


class _Transport:
    """The fixture fits in a single dispatch of the existing loadscope scheduler."""

    def __init__(self, rank, count):
        self.rank = rank
        self.nodes = [_Node(i) for i in range(count)]
        self.reports = []

    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session):
        config = session.config
        collections = _exchange([item.nodeid for item in session.items])
        assert all(ids == collections[0] for ids in collections)
        config.workeroutput = {}
        config.option.tx = ["webworker"] * len(self.nodes)
        scheduler = config.hook.pytest_xdist_make_scheduler(config=config, log=None)
        for node, ids in zip(self.nodes, collections, strict=True):
            scheduler.add_node(node)
            scheduler.add_node_collection(node, ids)
        scheduler.schedule()
        assert not scheduler.workqueue, "The fixture requires another dispatch"
        session.items[:] = [session.items[i] for i in self.nodes[self.rank].indices]

    def pytest_runtest_logreport(self, report):
        self.reports.append(report._to_json())

    @pytest.hookimpl(wrapper=True)
    def pytest_sessionfinish(self, session):
        from tools.verification_plugin import JobPlugin

        result = yield
        config = session.config
        outputs = _exchange((config.workeroutput, self.reports))
        if self.rank == 0:
            plugin = next(
                p
                for p in config.pluginmanager.get_plugins()
                if isinstance(p, JobPlugin)
            )
            del config.workeroutput
            for index, (output, reports) in enumerate(outputs):
                node = self.nodes[index]
                node.workeroutput = output
                plugin.pytest_testnodedown(node)
                if index:
                    for report in reports:
                        plugin.pytest_runtest_logreport(
                            pytest.TestReport._from_json(report)
                        )
            plugin.pytest_sessionfinish()
        return result


def worker(job, rank, count, target):
    import os

    os.environ["VERIFICATION_REPORTS"] = "/reports"
    status = pytest.main(
        [
            target,
            "-p",
            "tools.verification_plugin",
            "--verification-job",
            job,
            "-p",
            "no:cacheprovider",
            "-p",
            "no:faulthandler",
            "-q",
            "--capture=sys",
            "-m",
            "",
        ],
        plugins=[_Transport(rank, count)] if count else [],
    )
    raise SystemExit(status)


def run_job(job, count, directory, target="tests/test_ci_changes.py"):
    import js
    from pyjs import run_sync

    name = "".join(c if c.isalnum() else "-" for c in job.lower()) + ".json"
    output = "/reports/" + name
    requests = [
        {
            "setup": "import os, sys; os.chdir('/repo'); sys.path.insert(0, '/repo')",
            "source": f"from tests._browser_verification import worker\nworker({job!r}, {i}, {count}, {target!r})",
            "outputs": [output] if i == 0 else [],
            "timeout": 300,
        }
        for i in range(count or 1)
    ]
    runs = json.loads(run_sync(js.verificationWorkers(json.dumps(requests))))
    assert len(runs) == len(requests)
    for run in runs:
        proc = subprocess.CompletedProcess(
            ["pytest"], run["returncode"], run["stdout"], run["stderr"]
        )
        if proc.returncode not in {0, 5}:
            return proc
    (Path(directory) / name).write_text(runs[0]["files"][output])
    return subprocess.CompletedProcess(
        ["pytest"],
        min(r["returncode"] for r in runs),
        "\n".join(r["stdout"] for r in runs),
        "\n".join(r["stderr"] for r in runs),
    )
