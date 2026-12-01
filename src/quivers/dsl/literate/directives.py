"""``{experiment}`` directives: results woven into a literate document.

A directive is a fence whose info string is ``{experiment}`` and the name of
an experiment of the document's module::

    ```{experiment} fit_boolean
    :hash: 3f2a...
    :program: 9c41...
    responses: mean 0.734 sd 0.051
    ```

Weaving (``qvr weave``) runs the experiment, or reads its stored record, and
writes the body: the experiment's hash, the hash of the program it ran, and
the result. The hash makes every woven number traceable to the exact
program, data, and configuration that produced it, and a woven result whose
recorded hash is no longer the experiment's hash is stale and refused.
"""

from __future__ import annotations

import re

import didactic.api as dx

from quivers.dsl.literate.blocks import dedent, indent_body

DIRECTIVE = re.compile(
    r"^(?P<indent>[ \t]*)```\{experiment\}[ \t]+(?P<name>[A-Za-z_][A-Za-z0-9_.]*)[ \t]*\n"
    r"(?P<body>.*?)^(?P=indent)```",
    re.M | re.S,
)
"""An ``{experiment}`` directive fence: its indentation, experiment, and body."""

_FIELD = re.compile(r"^:(?P<key>[a-z]+):[ \t]*(?P<value>\S*)[ \t]*$", re.M)


class ExperimentDirective(dx.Model):
    """One ``{experiment}`` directive of a document.

    Parameters
    ----------
    experiment : str
        The experiment it weaves.
    line : int
        The 1-based line of the opening fence.
    column : int
        The 0-based column of the experiment's name.
    indent : str
        The fence's indentation.
    start : int
        The character offset of the body in the document.
    end : int
        The character offset one past the body.
    body : str
        The body with the indentation removed.
    recorded_hash : str
        The ``:hash:`` the body records, or empty for an unwoven directive.
    """

    experiment: str
    line: int
    column: int
    indent: str
    start: int
    end: int
    body: str
    recorded_hash: str = ""


def experiment_directives(text: str) -> tuple[ExperimentDirective, ...]:
    """The ``{experiment}`` directives of a document.

    Parameters
    ----------
    text : str
        The document.

    Returns
    -------
    tuple[ExperimentDirective, ...]
        The directives in document order.
    """
    found: list[ExperimentDirective] = []
    for match in DIRECTIVE.finditer(text):
        body = dedent(match.group("indent"), match.group("body"))
        fields = {
            item.group("key"): item.group("value") for item in _FIELD.finditer(body)
        }
        name_start = match.start("name")
        found.append(
            ExperimentDirective(
                experiment=match.group("name"),
                line=text.count("\n", 0, match.start()) + 1,
                column=name_start - (text.rfind("\n", 0, name_start) + 1),
                indent=match.group("indent"),
                start=match.start("body"),
                end=match.end("body"),
                body=body,
                recorded_hash=fields.get("hash", ""),
            )
        )
    return tuple(found)


def woven_body(fields: tuple[tuple[str, str], ...], lines: tuple[str, ...]) -> str:
    """The body a woven directive holds.

    Parameters
    ----------
    fields : tuple[tuple[str, str], ...]
        The ``:key: value`` fields, in order; ``hash`` first.
    lines : tuple[str, ...]
        The rendered result.

    Returns
    -------
    str
        The fields, then the result, one per line.
    """
    rendered = [f":{key}: {value}" for key, value in fields]
    rendered.extend(lines)
    return "".join(line + "\n" for line in rendered)


def weave_directives(text: str, bodies: dict[int, str]) -> str:
    """A document with some directives' bodies replaced.

    Parameters
    ----------
    text : str
        The document.
    bodies : dict[int, str]
        The new body (dedented) of each directive, by its fence's line.

    Returns
    -------
    str
        The document with those bodies written in, indented like their
        fences; every other character is unchanged.
    """
    pieces: list[str] = []
    cursor = 0
    for directive in experiment_directives(text):
        if directive.line not in bodies:
            continue
        pieces.append(text[cursor : directive.start])
        pieces.append(indent_body(directive.indent, bodies[directive.line]))
        cursor = directive.end
    pieces.append(text[cursor:])
    return "".join(pieces)


__all__ = [
    "DIRECTIVE",
    "ExperimentDirective",
    "experiment_directives",
    "weave_directives",
    "woven_body",
]
