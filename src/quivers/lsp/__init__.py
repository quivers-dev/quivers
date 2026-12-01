"""QVR Language Server.

Public entry: `build_server` returns a configured pygls
``LanguageServer`` that speaks LSP 3.17 over stdio. The ``qvr lsp``
subcommand wraps it with stdio and TCP plumbing.

The server reuses every analytic component the REPL uses: per-document
state in the style of [`ReplSession`][quivers.cli.ReplSession],
[`tokenize`][quivers.cli.tokenize] for semantic tokens, and
[`all_completions`][quivers.cli.all_completions] for completion. There
is no duplicate parser, type-checker, or token vocabulary.
"""

from quivers.lsp.holes import (
    HoleFill,
    HoleSpan,
    fill_candidates,
    fill_edit,
    goal_at,
    goals_of,
    hole_diagnostics,
    hole_span,
    render_goal,
)
from quivers.lsp.notation import (
    NotationTarget,
    notation_definition,
    notation_hover,
    quotation_at,
)
from quivers.lsp.server import SERVER_NAME, SERVER_VERSION, build_server
from quivers.lsp.workspace import (
    SpanLocation,
    Workspace,
    byte_offset,
    file_of_uri,
    line_column,
)

__all__ = [
    "HoleFill",
    "HoleSpan",
    "NotationTarget",
    "SERVER_NAME",
    "SERVER_VERSION",
    "fill_candidates",
    "fill_edit",
    "goal_at",
    "goals_of",
    "hole_diagnostics",
    "hole_span",
    "notation_definition",
    "notation_hover",
    "quotation_at",
    "render_goal",
    "SpanLocation",
    "Workspace",
    "build_server",
    "byte_offset",
    "file_of_uri",
    "line_column",
]
