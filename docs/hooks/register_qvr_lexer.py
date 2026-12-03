"""Register the authoritative QVR lexer during MkDocs builds.

The project is installed before both local and CI documentation builds, so the
site can use the same tree-sitter-backed lexer as the REPL and Python tooling.
Keeping a second regex approximation here allowed the documentation vocabulary
to drift from the grammar; in particular, ``sample`` and ``define`` were
rendered as ordinary identifiers.
"""

import re

import pygments.lexers

from quivers.dsl.pygments_lexer import QvrLexer


# Intercept get_lexer_by_name so codehilite / pymdownx-highlight pick up the
# in-tree lexer for the ``qvr`` alias regardless of entry-point cache state.
_original_get_lexer_by_name = pygments.lexers.get_lexer_by_name


def _patched_get_lexer_by_name(_alias, **options):
    if _alias == "qvr":
        return QvrLexer(**options)
    return _original_get_lexer_by_name(_alias, **options)


pygments.lexers.get_lexer_by_name = _patched_get_lexer_by_name

# Patch references captured by codehilite / pymdownx at import time. Each is
# best-effort because MkDocs installations may omit one of the extensions.
try:
    import markdown.extensions.codehilite as _ch

    _ch.get_lexer_by_name = _patched_get_lexer_by_name
except ImportError:
    pass

try:
    import pymdownx.highlight as _hl

    if hasattr(_hl, "get_lexer_by_name"):
        _hl.get_lexer_by_name = _patched_get_lexer_by_name
except ImportError:
    pass


def on_startup(**kwargs):
    """MkDocs hook entry point; module import performs registration."""
    pass


_FENCE = re.compile(r"^(?P<indent>[ \t]*)(?P<marker>`{3,}|~{3,})(?P<info>.*)$")
_FILE_MARKER = re.compile(r"<!--\s*compile:\s*file\s+(?P<path>\S+?\.qvr)\b")


def titled_qvr_fences(markdown: str) -> str:
    """Give literate example fences and package file blocks a title.

    A literate module's example fence carries the word ``example`` after the
    language, which the fenced-code extension does not read as an option, so
    it would print the fence as text; it is shown as a QVR block titled
    ``example``. A block marked ``compile: file PATH`` is titled with its
    path. Fences nested in a longer outer fence, which show Markdown source,
    are left as written.

    Parameters
    ----------
    markdown : str
        A page's Markdown.

    Returns
    -------
    str
        The page with those fences opened as ```` ```qvr title="..." ````.
    """
    lines = markdown.split("\n")
    open_marker: str | None = None
    for index, line in enumerate(lines):
        match = _FENCE.match(line)
        if match is None:
            continue
        marker, info = match.group("marker"), match.group("info").strip()
        if open_marker is None:
            open_marker = marker
            if marker != "```":
                continue
            title = None
            if info == "qvr example":
                title = "example"
            elif info == "qvr" and index > 0:
                file = _FILE_MARKER.search(lines[index - 1])
                title = file.group("path") if file is not None else None
            if title is not None:
                lines[index] = f'{match.group("indent")}```qvr title="{title}"'
        elif (
            not info and marker[0] == open_marker[0] and len(marker) >= len(open_marker)
        ):
            open_marker = None
    return "\n".join(lines)


def on_page_markdown(markdown, **kwargs):  # noqa: ARG001
    """MkDocs hook: title literate example fences and package file blocks."""
    return titled_qvr_fences(markdown)
