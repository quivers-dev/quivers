"""Exclude generated API source listings from the Material search index."""

import re


_SOURCE_DETAILS = re.compile(r'<details(?P<attrs>\s[^>]*)>')
_SOURCE_CLASS = re.compile(r'\bclass="[^"]*\bmkdocstrings-source\b[^"]*"')


def on_page_content(html, **_):
    """Keep generated source on the page and out of search results."""
    return _SOURCE_DETAILS.sub(
        lambda match: (
            '<details data-search-exclude="true"' + match["attrs"] + ">"
            if _SOURCE_CLASS.search(match["attrs"])
            else match[0]
        ),
        html,
    )
