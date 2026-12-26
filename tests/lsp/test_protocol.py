"""Language-server initialization and document updates over stdio JSON-RPC."""

from __future__ import annotations

from io import BytesIO
import json
import subprocess
import sys

import pytest

from quivers import __version__


@pytest.mark.timeout(60)
def test_lsp_stdio_handshake_diagnostics_and_close() -> None:
    if sys.platform == "emscripten":
        from quivers.lsp._worker import _WorkerSession

        session = _WorkerSession()
        output = BytesIO()

        def exchange(frame):
            nonlocal output
            assert not output.read(), "unread language server reply"
            output = BytesIO(session.exchange(frame))

        _conversation(exchange, lambda: output)
        assert session.exit_code == 0
        return

    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from quivers.cli.lsp import _entry; raise SystemExit(_entry())",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None and process.stdout is not None

    def write(frame):
        process.stdin.write(frame)
        process.stdin.flush()

    try:
        _conversation(write, lambda: process.stdout)
        assert process.wait(timeout=10) == 0
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=10)


def _conversation(write, read):
    def send(method, params, identifier=None):
        message = {"jsonrpc": "2.0", "method": method, "params": params}
        if identifier is not None:
            message["id"] = identifier
        body = json.dumps(message).encode()
        write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)

    def receive():
        headers = {}
        while (line := read().readline()) not in (b"\r\n", b"\n"):
            assert line, "server closed stdout before returning a protocol message"
            key, value = line.decode().split(":", 1)
            headers[key.lower()] = value.strip()
        return json.loads(read().read(int(headers["content-length"])))

    send(
        "initialize",
        {
            "processId": None,
            "rootUri": None,
            "capabilities": {"general": {"positionEncodings": ["utf-8", "utf-16"]}},
        },
        1,
    )
    response = receive()
    assert response["result"]["serverInfo"]["version"] == __version__
    assert response["result"]["capabilities"]["positionEncoding"] == "utf-16"
    send("initialized", {})
    uri = "untitled:tooling.qvr"
    send(
        "textDocument/didOpen",
        {
            "textDocument": {
                "uri": uri,
                "languageId": "qvr",
                "version": 1,
                "text": (
                    "object Row : FinSet _\n"
                    "object Out : Real 1\n"
                    "program regression(x : Real[Fin Row]) : Row -> Out\n"
                    "    let b <- sample Normal(loc=0.0, scale=1.0)\n"
                    "    let mu = b * x\n"
                    "    observe y : Row <- Normal(loc=mu, scale=1.0)\n"
                    "    return b\n"
                    "export regression\n"
                ),
            }
        },
    )
    assert receive()["params"]["diagnostics"] == []
    send(
        "textDocument/hover",
        {"textDocument": {"uri": uri}, "position": {"line": 4, "character": 17}},
        3,
    )
    assert "x : Real[Fin Row]" in receive()["result"]["contents"]["value"]
    send(
        "textDocument/definition",
        {"textDocument": {"uri": uri}, "position": {"line": 4, "character": 17}},
        4,
    )
    definition = receive()["result"]
    assert definition[0]["range"]["start"]["line"] == 2
    send(
        "textDocument/didChange",
        {
            "textDocument": {"uri": uri, "version": 2},
            "contentChanges": [{"text": "@@@ invalid @@@"}],
        },
    )
    assert receive()["params"]["diagnostics"]
    send("textDocument/didClose", {"textDocument": {"uri": uri}})
    assert receive()["params"]["diagnostics"] == []
    send("shutdown", None, 2)
    assert receive()["id"] == 2
    send("exit", None)


def test_worker_exit_without_shutdown_preserves_failure_status() -> None:
    from quivers.lsp._worker import _WorkerSession

    session = _WorkerSession()
    body = b'{"jsonrpc":"2.0","method":"exit"}'
    frame = f"Content-Length: {len(body)}\r\n\r\n".encode() + body
    assert session.exchange(frame) == b""
    assert session.exit_code == 1
    with pytest.raises(RuntimeError, match="exited"):
        session.exchange(frame)
