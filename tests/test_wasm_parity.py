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


def test_worker_batches_preserve_every_id_and_keep_files_together(runner):
    nodes = [f"tests/test_a.py::test_a[{i}]" for i in range(1801)]
    other = ["tests/test_b.py::test_b"]
    assert list(runner["batches"](nodes + other)) == [nodes, other]


def test_corpus_measurement_has_its_own_worker_and_time_budget(runner):
    first = ["tests/test_a.py::test_a"]
    corpus = ["tests/transpile/test_support_matrix_docs.py::test_all"]
    last = ["tests/test_b.py::test_b"]
    assert list(runner["batches"](first + corpus + last)) == [first, corpus, last]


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
    with pytest.raises(ValueError, match="input name"):
        measure(dict(request, files={"../source.stan": ""}), ["stan"])
    with pytest.raises(ValueError, match="differs from checkout"):
        measure(dict(request, files={"probe.py": ""}), ["stan"])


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
    package = runpy.run_path(str(directory / "build.py"))["runtime_package"]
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
        link = tarfile.TarInfo("lib/alias.so")
        link.type = tarfile.SYMTYPE
        link.linkname = "libtorch.so"
        archive.addfile(link)
    package(source, output, work)
    assert (work / names[2]).read_text() == names[2]
    with tarfile.open(output) as archive:
        assert archive.getnames() == [*names[:2], *names[4:], link.name]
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


@pytest.mark.parametrize(
    ("size", "used", "guarded"),
    [
        (65536, 512, 65536),
        (131072, 512, 131072),
        (5242880, 512, 262144),
        (5242880, 262144, 262144 + 49152),
    ],
)
def test_stack_guard_only_narrows_real_worker_bounds(monkeypatch, size, used, guarded):
    import ctypes
    from types import SimpleNamespace

    directory = Path(__file__).resolve().parents[1] / "tools/torch-wasm"
    calls = []
    low = 8192
    high = low + size
    api = SimpleNamespace(
        emscripten_stack_get_base=lambda: high,
        emscripten_stack_get_current=lambda: high - used,
        emscripten_stack_get_end=lambda: low,
        PyThreadState_Get=lambda: 23,
        PyUnstable_ThreadState_SetStackProtection=lambda *args: calls.append(args) or 0,
    )
    with monkeypatch.context() as patch:
        patch.setattr(ctypes, "PyDLL", lambda _: api)
        patch.setattr(sys, "platform", "emscripten")
        bounds = runpy.run_path(str(directory / "browser_stack.py"))["BOUNDS"]
    assert bounds == (size, guarded)
    assert calls == ([(23, high - guarded, guarded)] if size > guarded else [])
