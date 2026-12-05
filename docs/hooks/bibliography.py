"""Render author-year citations and page bibliographies from one BibTeX file.

Use ``[@key]`` or ``[@key; @another]`` in prose. Fenced and inline code are
left alone. Unknown keys fail the build rather than producing broken citations.
The references page uses ``<!-- bibliography: all -->`` for the full list.
"""

from __future__ import annotations

from html import escape
from html.parser import HTMLParser
from pathlib import Path
import re

from mkdocs.exceptions import PluginError
from mkdocs.structure.toc import AnchorLink
from pybtex.backends.html import Backend
from pybtex.database import parse_file
from pybtex.plugin import find_plugin
from pybtex.richtext import Text


_CITATION = re.compile(r"\[@([^\]]+)\]")
_KEYS = re.compile(r"[A-Za-z0-9_:-]+(?:\s*;\s*@[A-Za-z0-9_:-]+)*")
_ALL = "<!-- bibliography: all -->"
_LITERAL_ELEMENTS = {"a", "code", "pre", "script", "style", "textarea"}
_data = None
_formatted: dict[str, str] = {}
_backend = Backend()


def on_config(config):
    """Parse and format all entries once, including uncited entries."""
    global _data, _formatted
    source = Path(config["docs_dir"]) / "references.bib"
    try:
        _data = parse_file(str(source))
        for entry in _data.entries.values():
            # Maintainer tutorials often have a version but no publication date.
            # Keep that absence explicit in both labels and formatted entries.
            entry.fields.setdefault("year", "n.d.")
            for field in ("url", "doi"):
                if field in entry.fields:
                    entry.fields[field] = re.sub(
                        r"\\+([_%&#])", r"\1", entry.fields[field]
                    )
                    entry.fields[field] = re.sub(
                        r"\\+textasciitilde(?:\{\})?\s*", "~", entry.fields[field]
                    )
        # Disambiguate distinct works with the same author-year label in both
        # the inline citation and the formatted entry, without altering BibTeX.
        groups: dict[str, list[str]] = {}
        for key in _data.entries:
            groups.setdefault(_label(key), []).append(key)
        for keys in groups.values():
            if len(keys) > 1:
                keys.sort(key=lambda key: _data.entries[key].fields["title"])
                for index, key in enumerate(keys):
                    entry = _data.entries[key]
                    separator = "-" if entry.fields["year"] == "n.d." else ""
                    entry.fields["year"] += separator + chr(ord("a") + index)
        style = find_plugin("pybtex.style.formatting", "plain")()
        _formatted = {
            entry.key: entry.text.render(_backend)
            for entry in style.format_bibliography(_data)
        }
    except Exception as error:
        raise PluginError(f"Cannot format {source}: {error}") from error
    return config


def _label(key: str) -> str:
    entry = _data.entries[key]
    people = entry.persons.get("author") or entry.persons.get("editor") or []
    names = [" ".join(person.prelast_names + person.last_names) for person in people]
    if not names:
        author = entry.fields.get("organization", entry.fields["title"])
    elif len(names) == 1:
        author = names[0]
    elif len(names) == 2:
        author = " and ".join(names)
    else:
        author = names[0] + " et al."
    year = entry.fields.get("year", "n.d.")
    if entry.fields.get("pubstate") == "forthcoming":
        year = "forthcoming"
    return Text.from_latex(f"{author}, {year}").render(_backend)


def _references(keys: list[str]) -> str:
    return (
        '\n\n<div class="qv-references">\n'
        + "\n".join(
            f'<p id="ref-{escape(key, quote=True)}">{_formatted[key]}</p>'
            for key in keys
        )
        + "\n</div>\n"
    )


class _CitationMarkup(HTMLParser):
    """Find citations in prose, preserving the renderer's original HTML."""

    def __init__(self, html: str, source: str):
        super().__init__(convert_charrefs=False)
        self.source = source
        self.line_offsets = [0, *(match.end() for match in re.finditer("\n", html))]
        self.literal_depth = 0
        self.used: dict[str, None] = {}
        self.edits: list[tuple[int, int, str]] = []
        self.full_bibliography = False

    def source_offset(self) -> int:
        line, column = self.getpos()
        return self.line_offsets[line - 1] + column

    def handle_starttag(self, tag, attrs):
        if tag in _LITERAL_ELEMENTS:
            self.literal_depth += 1

    def handle_endtag(self, tag):
        if tag in _LITERAL_ELEMENTS:
            self.literal_depth -= 1

    def handle_comment(self, data):
        if not self.literal_depth and f"<!--{data}-->" == _ALL:
            start = self.source_offset()
            self.edits.append((start, start + len(_ALL), _references(list(_formatted))))
            self.full_bibliography = True

    def handle_data(self, data):
        if self.literal_depth or "[@" not in data:
            return
        offset = self.source_offset()
        for match in _CITATION.finditer(data):
            replacement = self.link_group(match)
            self.edits.append((offset + match.start(), offset + match.end(), replacement))

    def link_group(self, match):
        raw = match.group(1)
        if not _KEYS.fullmatch(raw):
            raise PluginError(
                f"Invalid citation {match.group(0)!r} in {self.source}"
            )
        keys = [key.strip().lstrip("@") for key in raw.split(";")]
        links = []
        for key in keys:
            if key not in _formatted:
                raise PluginError(f"Unknown citation {key!r} in {self.source}")
            self.used[key] = None
            links.append(
                f'<a class="qv-citation" href="#ref-{escape(key, quote=True)}">{_label(key)}</a>'
            )
        return "(" + "; ".join(links) + ")"


def on_page_content(html, page, **kwargs):
    """Link citations in rendered prose, including generated API documentation."""
    if "[@" not in html and _ALL not in html:
        return html
    markup = _CitationMarkup(html, page.file.src_uri)
    markup.feed(html)
    markup.close()
    parts = []
    start = 0
    for left, right, replacement in markup.edits:
        parts.extend((html[start:left], replacement))
        start = right
    parts.append(html[start:])
    if markup.used and not markup.full_bibliography:
        items = page.toc.items
        if items and items[-1].level == 1:
            items = items[-1].children
        items.append(AnchorLink("Cited sources", "cited-sources", 2))
        parts.append(
            '\n<h2 id="cited-sources">Cited sources'
            '<a class="headerlink" href="#cited-sources" title="Permanent link">&para;</a></h2>'
        )
        parts.append(_references(list(markup.used)))
    return "".join(parts)
