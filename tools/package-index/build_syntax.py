"""Export the docs lexer's rules and build its QVR parser for the reader."""

import json
import re
import subprocess
from pathlib import Path

from pygments import format as format_tokens
from pygments.formatters.html import HtmlFormatter
from pygments.token import Name, Punctuation, _TokenType

from quivers.dsl import pygments_lexer as lexer
from quivers.dsl.literate.blocks import CUMULATIVE_MODES, FENCE, INCLUDE, MARKER

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
GRAMMAR = HERE.parents[1] / "grammars" / "qvr"


def main() -> None:
    """Build the browser assets from the same checkout as MkDocs."""
    BUILD.mkdir(exist_ok=True)
    (BUILD / "publication.json").write_text(
        json.dumps(
            {
                "license": (HERE.parents[1] / "LICENSE").read_text(encoding="utf-8"),
                "runner": (HERE / "check_publication.py").read_text(encoding="utf-8"),
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(
        ["tree-sitter", "build", "--wasm", "-o", str(BUILD / "qvr.wasm")],
        cwd=GRAMMAR,
        check=True,
    )
    formatter = HtmlFormatter(nowrap=True)

    def classes(token: _TokenType) -> str:
        # Format one token so subclasses such as Comment.Doc inherit the
        # same parent classes that the HTML documentation receives.
        span = format_tokens([(token, "x")], formatter)
        match = re.search(r'class="([^"]+)"', span)
        return match[1] if match else ""

    def export(rules: tuple[lexer._Rule, ...]) -> list[list[object]]:
        return [
            [classes(token), sorted(names), sorted(parents), sorted(fields)]
            for token, names, parents, fields in rules
        ]

    def pattern(source: str) -> str:
        """Convert the scan_blocks patterns' named groups to ECMAScript."""
        return source.replace("(?P<", "(?<").replace("(?P=indent)", r"\k<indent>")

    styles = {
        "blocks": {
            "fence": pattern(FENCE.pattern),
            "marker": pattern(MARKER.pattern),
            "include": INCLUDE.pattern,
            "cumulative": sorted(CUMULATIVE_MODES),
        },
        "identifier": export(lexer._IDENTIFIER_RULES),
        "leaf": export(lexer._LEAF_RULES),
        "context": {
            "variable": classes(Name.Variable),
            "parameter": classes(Name.Variable.Parameter),
            "punctuation": classes(Punctuation),
            "function": classes(Name.Function),
            "attribute": classes(Name.Attribute),
            "decorator": classes(Name.Decorator),
        },
    }
    (BUILD / "styles.json").write_text(json.dumps(styles), encoding="utf-8")


if __name__ == "__main__":
    main()
