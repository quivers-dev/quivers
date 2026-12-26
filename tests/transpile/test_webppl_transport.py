"""Check which WebPPL errors require the native CLI stack."""

import json
import sys

import pytest


@pytest.mark.parametrize("overflow", [False, True])
def test_only_webppl_stack_overflow_can_request_the_cli(
    tmp_path, monkeypatch, overflow
):
    import subprocess
    from types import SimpleNamespace

    from tests.transpile import _docker, _webppl

    script = tmp_path / "driver.wppl"
    script.write_text("display(1)")
    diagnostic = (
        "RangeError: Maximum call stack size exceeded"
        if overflow
        else "Error: invalid program"
    )
    result = json.dumps(dict(returncode=1, stdout="", stderr=diagnostic))
    monkeypatch.setattr(sys, "platform", "emscripten")
    monkeypatch.setitem(
        sys.modules,
        "js",
        SimpleNamespace(comparisonImages="languages", runWebPPL=lambda source: result),
    )
    monkeypatch.setitem(sys.modules, "pyjs", SimpleNamespace(run_sync=lambda x: x))
    requests = []

    def reference(request):
        requests.append(request)
        return json.dumps(
            dict(returncode=0, stdout="1\nundefined\n", stderr="", files={})
        )

    monkeypatch.setattr(_docker, "_measure_target", reference)
    if overflow:
        assert _webppl.run_webppl(script).stdout == "1\n"
        assert requests[0]["files"] == {"driver.wppl": script.read_text()}
        assert requests[0]["tool"] == "node"
    else:
        with pytest.raises(subprocess.CalledProcessError):
            _webppl.run_webppl(script)
        assert not requests
