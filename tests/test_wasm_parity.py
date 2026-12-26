"""The browser summary must account for the same tests as native CI."""

import json
from pathlib import Path
import runpy
import sys

import pytest


@pytest.fixture
def runner(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "tools/torch-wasm"
    monkeypatch.syspath_prepend(str(directory))
    monkeypatch.delitem(sys.modules, "report", raising=False)
    try:
        return runpy.run_path(str(directory / "ci.py"))
    finally:
        sys.modules.pop("report", None)


def test_build_retries_transient_responses_only(monkeypatch):
    import io
    from urllib.error import HTTPError
    from unittest.mock import Mock

    directory = Path(__file__).resolve().parents[1] / "tools/torch-wasm"
    monkeypatch.syspath_prepend(str(directory))
    download = runpy.run_path(str(directory / "build.py"))["_download"]
    url = "https://example.org/test.whl"
    wait = Mock()
    busy = HTTPError(url, 503, "Busy", {}, None)
    missing = HTTPError(url, 404, "Missing", {}, None)
    get = Mock(side_effect=[busy, io.BytesIO(b"wheel"), missing])
    monkeypatch.setitem(download.__globals__, "urlopen", get)
    monkeypatch.setitem(download.__globals__, "sleep", wait)
    assert download(url) == b"wheel"
    with pytest.raises(HTTPError, match="404"):
        download(url)
    wait.assert_called_once_with(2)
    assert get.call_count == 3


def test_expired_program_leaves_the_browser_callback_running(monkeypatch):
    from types import FunctionType, SimpleNamespace

    from tests.cli.release_values import read_programs

    clock = SimpleNamespace(now=0)
    completed = []

    def callback():
        clock.now = 2
        completed.append("callback")

    # Model reentry while Python is waiting for the worker to wake it.
    wake = FunctionType(
        callback.__code__, {"__name__": "pyjs.webloop"}, closure=callback.__closure__
    )
    monitor = sys.monitoring
    tools = [monitor.get_tool(i) for i in range(6)]
    worker = SimpleNamespace(
        platform="emscripten", monitoring=monitor, _getframe=sys._getframe
    )
    monkeypatch.setattr(read_programs, "sys", worker)
    monkeypatch.setattr(
        read_programs, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    with pytest.raises(read_programs.OutOfTime, match="exceeded 1 seconds"):
        with read_programs.time_limit(1):
            wake()
            completed.append("program")
    assert completed == ["callback"]
    assert tools == [monitor.get_tool(i) for i in range(6)]


def test_browser_export_requires_exact_checkout_bytes(tmp_path):
    from tests._checkout import link_head

    (tmp_path / "src").mkdir()
    source = tmp_path / "src" / "empty.py"
    source.write_bytes(b"")
    # Git's empty blob. A modified file with the same path must be refused.
    files = {"src/empty.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"}
    (tmp_path / "checkout.json").write_text(json.dumps({"HEAD": files}))
    exported = tmp_path / "exported"
    link_head(tmp_path, ("src",), exported)
    assert (exported / "src" / "empty.py").samefile(source)
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from HEAD"):
        link_head(tmp_path, ("src",), tmp_path / "stale")


def test_worker_batches_preserve_every_id_and_keep_files_together(runner):
    nodes = [f"tests/test_a.py::test_a[{i}]" for i in range(1801)]
    other = ["tests/test_b.py::test_b"]
    assert list(runner["batches"](nodes + other)) == [nodes, other]


@pytest.mark.parametrize(
    "path",
    [
        "tests/transpile/test_support_matrix_docs.py",
        "tests/benchmarks/parity/test_spectral.py",
        "tests/benchmarks/parity/test_ode.py",
        "tests/relation_engine/test_memory.py",
    ],
)
def test_large_measurement_has_its_own_worker_and_time_budget(runner, path):
    first = ["tests/test_a.py::test_a"]
    corpus = [path + "::test_all"]
    last = ["tests/test_b.py::test_b"]
    assert list(runner["batches"](first + corpus + last)) == [first, corpus, last]


@pytest.mark.parametrize(
    "case",
    [
        "tests/test_program_theory.py::test_program_schema_validates",
        "tests/test_gallery_sweep.py::test_gallery_deduction_fits",
    ],
)
def test_package_examples_run_in_a_fresh_final_worker(runner, case):
    examples = [f"{case}[{stem}]" for stem in ("quantifier_scope", "montague_nli")]
    other = ["tests/test_program.py::test_program"]
    assert list(runner["batches"](examples + other)) == [other, examples]
    assert list(runner["batches"](examples)) == [examples]


def test_last_worker_can_finish_recovery_within_job_budget(runner):
    budget = runner["worker_budget"]
    assert budget(15000, pending=2) == 5400
    assert budget(14700, pending=1) == 14700
    assert budget(900, pending=2) == budget(900, pending=1) == 900


@pytest.mark.parametrize(
    "condition",
    [
        "passed",
        "comparison",
        "unassigned comparison",
        "declared skip",
        "unexpected skip",
        "missing job",
        "missing exit",
        "missing case",
        "browser only",
        "failed teardown",
        "worker crash",
        "duplicate",
        "collection error",
    ],
)
def test_incomplete_browser_runs_cannot_certify_parity(
    tmp_path, runner, condition, capsys
):
    case = "tests/test_a.py::test_a"
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"jobs": {"library": [case]}, "skips": ["no GPU"]}))

    def save(index, events, status=0):
        log = tmp_path / f"{index}-0.log"
        log.write_text("".join("QVRTEST " + json.dumps(e) + "\n" for e in events))
        data = runner["compare"]({case}, log)
        data.update(job=index, status=status)
        log.with_suffix(".json").write_text(json.dumps(data))

    collection = [["count", 1], ["items", [case]]]
    inventory = collection.copy()
    if condition == "browser only":
        inventory = [["count", 2], ["items", [case, "tests/test_b.py::test_b"]]]
    if condition == "collection error":
        inventory.append(["collection", "tests/test_b.py", "failed", "import error"])
    save(0, [*inventory, ["exit", 0]])
    events = [*collection, ["start", case]]
    if "comparison" in condition:
        target = case if condition == "comparison" else "tests/test_b.py::test_b"
        events.append(["comparison", target, "panproto-test-stan"])
    if "skip" in condition:
        reason = "no GPU" if condition == "declared skip" else "unsupported"
        events.append(["setup", case, "skipped", reason])
    elif condition != "missing case":
        events.append(["call", case, "passed", ""])
    if condition == "failed teardown":
        events.append(["teardown", case, "failed", "cleanup failed"])
    if condition != "missing exit":
        events.append(["exit", 0])
    if condition != "missing job":
        save(1, events, 137 if condition == "worker crash" else 0)
    if condition == "duplicate":
        (tmp_path / "1-1.json").write_bytes((tmp_path / "1-0.json").read_bytes())

    assert runner["summarize"](plan, tmp_path) == (
        condition in {"passed", "declared skip", "comparison"}
    )
    if condition == "comparison":
        assert "| library | 1 | 0 | 1 | 0 | 0 | 0 | yes |" in capsys.readouterr().out


def test_foreign_probe_rejects_unassigned_targets_and_unverified_inputs():
    from tests.transpile._container import measure

    request = {"image": "stan", "script": "stan.py", "extension": "stan", "files": {}}
    with pytest.raises(ValueError, match="Unassigned"):
        measure(request, ["julia"])
    with pytest.raises(ValueError, match="Unassigned"):
        measure({"image": "emcc", "digest": "unknown"}, [])
    with pytest.raises(ValueError, match="digest only"):
        measure({"image": "emcc", "digest": "unknown", "flags": []}, ["emcc"])
    with pytest.raises(ValueError, match="input name"):
        measure(dict(request, files={"../source.stan": ""}), ["stan"])
    with pytest.raises(ValueError, match="differs from checkout"):
        measure(dict(request, files={"probe.py": ""}), ["stan"])


def test_browser_that_never_collects_cannot_start_the_matrix(
    tmp_path, runner, monkeypatch
):
    import subprocess

    node = "tests/test_a.py::test_a"
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"jobs": {"library": [node]}, "skips": []}))
    results = tmp_path / "results"
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1)
    )
    with pytest.raises(SystemExit, match="before it could collect"):
        runner["run"](tmp_path, results, 0)
    assert json.loads((results / "0-0.json").read_bytes())["missing"] == [node]


def test_crash_continues_only_unstarted_cases_and_still_fails(
    tmp_path, runner, monkeypatch
):
    import subprocess

    nodes = [f"tests/test_a.py::test_{name}" for name in ("first", "crash", "z", "a")]
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"jobs": {"library": nodes}, "skips": []}))
    attempts = []

    def launch(cmd, *, env, stdout, **kwargs):
        def event(*args):
            print("QVRTEST " + json.dumps(args), file=stdout)

        selected = json.loads(Path(env["QVR_WASM_SELECTION"]).read_text())
        attempts.append(selected)
        event("count", len(selected))
        event("items", selected)
        for item in selected:
            event("start", item)
            if item == nodes[1]:
                return subprocess.CompletedProcess(cmd, 1)
            event("call", item, "passed", "")
        event("exit", 0)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", launch)
    results = tmp_path / "results"
    runner["run"](tmp_path, results, 1)
    assert attempts == [nodes, nodes[2:]]
    assert json.loads((results / "1-0.json").read_text())["interrupted"] == [nodes[1]]
    assert not runner["summarize"](plan, results, 1)


def test_comparison_uses_only_the_assigned_host(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from tests.transpile import _docker
    from tests.transpile._container import probe_command

    monkeypatch.setattr(sys, "platform", "emscripten")
    monkeypatch.setitem(sys.modules, "js", SimpleNamespace(comparisonImages="stan"))
    monkeypatch.setattr(_docker, "docker_available", lambda: pytest.fail("local probe"))
    _docker.require_probe("panproto-test-stan")
    with pytest.raises(RuntimeError, match="no comparison tool"):
        _docker.require_probe("panproto-test-julia")

    argv = probe_command("panproto-test-stan", tmp_path, "probe.py", isolated=True)
    assert "PYTHONDONTWRITEBYTECODE=1" in argv
    assert "--network=none" in argv


def test_language_probe_reads_node_from_stdin(monkeypatch):
    from tests.transpile import _docker, _tools

    def probe(request):
        assert request["args"] == ["-"]
        assert request["files"] == {}
        assert request["input"] == "console.log(42)"
        return json.dumps(dict(returncode=0, stdout="42", stderr="", files={}))

    monkeypatch.setattr(_docker, "_measure_target", probe)
    result = _tools._language(
        ["node", "-"],
        input="console.log(42)",
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == "42"


def test_a_refused_position_is_distinct_from_a_broken_probe(tmp_path, monkeypatch):
    import subprocess

    from tests.transpile import _docker, _container

    script = Path(_docker.__file__).parent / "probes" / "_scripts" / "numpyro.py"
    (tmp_path / "probe.py").write_bytes(script.read_bytes())

    def measure(request):
        return json.dumps(_container.measure(request, ["numpyro"]))

    monkeypatch.setattr(_docker, "_measure_target", measure)
    for status, error in [(1, RuntimeError), (125, subprocess.CalledProcessError)]:

        def run(argv, **kwargs):
            return subprocess.CompletedProcess(argv, status, "", "bad position")

        monkeypatch.setattr(_container.subprocess, "run", run)
        with pytest.raises(error):
            _docker._comparison("panproto-test-numpyro", script, tmp_path, "py", 10)
        assert not (tmp_path / "result.json").exists()


def test_language_probe_keeps_jags_data_and_outputs_together(tmp_path, monkeypatch):
    from tests.transpile import _docker, _tools
    from tests.transpile._container import measure

    def probe(request):
        assert request["files"] == {
            "run.txt": 'model in "/io/model.jags"',
            "model.jags": "model {}",
        }
        return json.dumps(
            dict(returncode=0, stdout="ok", stderr="", files={"chain1.txt": "1"})
        )

    monkeypatch.setattr(_docker, "_measure_target", probe)
    (tmp_path / "model.jags").write_text("model {}")
    (tmp_path / "unrelated").write_text("private")
    script = tmp_path / "run.txt"
    script.write_text(f'model in "{tmp_path}/model.jags"')
    result = _tools._language(["jags", str(script)], capture_output=True)
    assert result.stdout == b"ok"
    assert (tmp_path / "chain1.txt").read_text() == "1"

    with pytest.raises(ValueError, match="Unassigned language"):
        measure({"image": "languages", "tool": "python"}, ["languages"])


def test_runtime_packages_keep_shared_objects_and_leave_headers_on_builder(
    monkeypatch, tmp_path
):
    import io
    import tarfile

    directory = Path(__file__).resolve().parents[1] / "tools/torch-wasm"
    monkeypatch.syspath_prepend(str(directory))
    build = runpy.run_path(str(directory / "build.py"))
    package = build["runtime_package"]
    modules = build["WorkerFiles"](tmp_path)
    source = tmp_path / "libtorch-fixture.tar.bz2"
    output = tmp_path / "runtime.tar.bz2"
    work = tmp_path / "work"
    names = (
        "info/index.json",
        "info/licenses/LICENSE",
        "include/header.h",
        "lib/libtorch.a",
        "lib/libtorch.so",
        "lib/torch/__init__.py",
    )
    with tarfile.open(source, "w:bz2") as archive:
        for name in names:
            entry = tarfile.TarInfo(name)
            entry.size = len(name)
            archive.addfile(entry, io.BytesIO(name.encode()))
        large = tarfile.TarInfo("lib/large.so")
        large.size = 2**20
        archive.addfile(large, io.BytesIO(b"x" * large.size))
        for n in range(2):
            script = tarfile.TarInfo(f"lib/model_{n}.py")
            script.size = 8192 + n
            archive.addfile(script, io.BytesIO(bytes([n]) * script.size))
        header = tarfile.TarInfo(
            "lib/python3.14/site-packages/torch/_inductor/wasm/sysroot/include/math.h"
        )
        header.size = 4
        archive.addfile(header, io.BytesIO(b"math"))
        link = tarfile.TarInfo("lib/alias.so")
        link.type = tarfile.SYMTYPE
        link.linkname = "libtorch.so"
        archive.addfile(link)
    package(source, output, work, modules)
    modules.finish()
    import gzip

    blobs = json.loads((tmp_path / "modules.json").read_text())
    assert list(blobs) == ["/lib/large.so"]
    assert (
        gzip.decompress((tmp_path / blobs["/lib/large.so"]).read_bytes())
        == b"x" * large.size
    )
    ranges = json.loads((tmp_path / "sources.json").read_bytes())
    sources = gzip.decompress((tmp_path / "sources.bin.gz").read_bytes())
    start, end = ranges["/" + names[5]]
    assert sources[start:end] == names[5].encode()
    start, end = ranges["/" + header.name]
    assert sources[start:end] == b"math"
    assert len(sources) == 16385 + len(names[5]) + header.size
    for n in range(2):
        start, end = ranges[f"/lib/model_{n}.py"]
        assert sources[start:end] == bytes([n]) * (8192 + n)
    assert (work / names[2]).read_text() == names[2]
    with tarfile.open(output) as archive:
        assert archive.getnames() == [*names[:2], names[4], link.name]
        assert archive.extractfile(link.name).read() == b"lib/libtorch.so"


def test_offline_syntax_probe_compiles_without_executing(monkeypatch):
    from tests.transpile._tools import run_tool

    argv = [
        "python",
        "-c",
        "import sys; compile(sys.stdin.buffer.read(), '<qvr>', 'exec')",
    ]
    monkeypatch.setattr(sys, "platform", "emscripten")
    assert (
        run_tool(argv, input=b"raise AssertionError", capture_output=True).returncode
        == 0
    )
    invalid = run_tool(argv, input=b"return 42", capture_output=True)
    assert invalid.returncode and b"SyntaxError" in invalid.stderr


def test_deferred_cleanup_reclaims_nested_python_containers():
    from tests._worker_stack import check_deferred_cleanup

    check_deferred_cleanup()
