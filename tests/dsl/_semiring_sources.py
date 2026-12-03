"""Deduction sources in a chosen semiring instance of ``std.semiring``."""

from __future__ import annotations

import re

_OPTION = re.compile(
    r"^(?P<indent>[ \t]*)deduction (?P<name>[\w.]+) :(?P<rest>[^\n]*?)"
    r"\[semiring=(?P<instance>\w+)(?P<separator>, )?"
    r"(?P<tail>[^\n]*)$",
    re.MULTILINE,
)


def with_semiring(source: str, semiring: str | None = None) -> str:
    """Run every deduction of a source in its named std.semiring instance.

    A header ``deduction G : A -> B [semiring=X, ...]`` (with ``SEMIRING``
    standing for ``semiring`` when given) becomes
    ``deduction G[S = std.semiring.X] : A -> B [...]``, and the source
    imports ``std.semiring``, indented like its first line.

    Parameters
    ----------
    source : str
        QVR text.
    semiring : str or None
        The instance ``SEMIRING`` stands for.

    Returns
    -------
    str
        The text.
    """
    text = source.replace("SEMIRING", semiring) if semiring is not None else source

    def header(match: re.Match[str]) -> str:
        tail = match["tail"]
        if match["separator"] is None:
            tail = tail.removeprefix("]")
            rest = match["rest"].rstrip()
            return (
                f"{match['indent']}deduction {match['name']}[S = std.semiring."
                f"{match['instance']}] :{rest}{tail}"
            )
        return (
            f"{match['indent']}deduction {match['name']}[S = std.semiring."
            f"{match['instance']}] :{match['rest']}[{tail}"
        )

    rewritten, count = _OPTION.subn(header, text)
    if not count:
        return rewritten
    stripped = rewritten.lstrip("\n")
    indent = stripped[: len(stripped) - len(stripped.lstrip(" \t"))]
    return f"{indent}import std.semiring\n\n{stripped}"
