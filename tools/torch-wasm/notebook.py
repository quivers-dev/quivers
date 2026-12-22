"""Connect JupyterLite requests to the existing Quivers kernel in a worker."""

import json

from quivers.kernel.quivers_kernel import QuiversKernel, _complete_source


def _notebook():
    events = []
    kernel = QuiversKernel(publish=lambda kind, data: events.append((kind, data)))

    def dispatch(kind, request, count):
        content = json.loads(request)
        kernel.execution_count = count
        events.clear()
        match kind:
            case "kernel_info":
                reply = {
                    "status": "ok",
                    "protocol_version": "5.2",
                    "implementation": kernel.implementation,
                    "implementation_version": kernel.implementation_version,
                    "language_info": kernel.language_info,
                    "banner": kernel.banner,
                    "help_links": [],
                }
            case "execute":
                reply = kernel.do_execute(
                    content["code"],
                    silent=content["silent"],
                    store_history=content.get("store_history", True),
                    user_expressions=content.get("user_expressions"),
                    allow_stdin=False,
                )
            case "inspect":
                reply = kernel.do_inspect(
                    content["code"],
                    content["cursor_pos"],
                    content.get("detail_level", 0),
                )
            case "complete":
                reply = kernel.do_complete(content["code"], content["cursor_pos"])
            case "is_complete":
                source = content["code"]
                if source.strip().startswith(":") or _complete_source(
                    source.splitlines()
                ):
                    reply = {"status": "complete"}
                else:
                    reply = {"status": "unknown"}
            case _:
                raise ValueError(f"Unknown kernel request {kind}")
        return json.dumps([reply, events])

    return dispatch
