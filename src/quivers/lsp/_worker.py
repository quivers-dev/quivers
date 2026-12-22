"""Run the QVR language server on complete LSP frames from a Web Worker."""

from __future__ import annotations

from io import BytesIO
from threading import Event

from pygls.io_ import StdoutWriter, run

from quivers.lsp.server import build_server


class _WorkerSession:
    """One workspace per port. Each message contains one complete stdio frame."""

    def __init__(self, *, target: str | None = None) -> None:
        self.server = build_server(target=target)
        self.exit_code: int | None = None
        self._stop = Event()

    def exchange(self, frame: bytes) -> bytes:
        """Feed pygls a complete request or notification and drain its replies."""
        if self._stop.is_set():
            raise RuntimeError("The language server has exited")
        output = BytesIO()
        self.server.protocol.set_writer(StdoutWriter(output))
        try:
            # pygls' synchronous reader handles Content-Length, decoding,
            # method lookup and error replies. All QVR handlers are synchronous.
            run(
                stop_event=self._stop,
                reader=BytesIO(frame),
                protocol=self.server.protocol,
                error_handler=self.server.report_server_error,
            )
        except SystemExit as exit:
            # The LSP exit notification closes stdout and exits the server.
            # Do not exit the interpreter hosting the editor.
            self.exit_code = int(exit.code) if isinstance(exit.code, int) else 1
            self._stop.set()
            self.server.shutdown()
            return b""
        return output.getvalue()
