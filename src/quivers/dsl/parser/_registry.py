"""Parse-time registry singleton, ParseError, and the _Tree view."""

from __future__ import annotations

import bisect
import ctypes
import re
import subprocess

import didactic.api as dx
from panproto._native import AstParserRegistry

from quivers._grammar_build import _parser_artifacts


class ParseError(Exception):
    """Raised when ``.qvr`` source fails to parse or wrap into AST nodes.

    `parse` and `parse_file` raise it with a message that starts with
    the file path and locates the first syntax error.
    """


# ---------------------------------------------------------------------------
# panproto registry singleton
# ---------------------------------------------------------------------------

_REGISTRY: AstParserRegistry | None = None
_GRAMMAR_LIBRARY: ctypes.CDLL | None = None


def _registry() -> AstParserRegistry:
    """The registry that holds the current grammar, built on first use.

    It is panproto's bare registry. The grammars of the languages programs
    are translated to come from a companion package, which only the
    translation loads.

    Returns
    -------
    AstParserRegistry
        The registry, with the grammar under the name ``qvr``.

    Raises
    ------
    ParseError
        If the packaged parser is missing, fails its integrity check, or
        does not load.
    """
    global _GRAMMAR_LIBRARY, _REGISTRY
    if _REGISTRY is None:
        try:
            grammar_dir, library_path = _parser_artifacts()
            source_dir = grammar_dir / "src"
            library = ctypes.CDLL(str(library_path))
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            raise ParseError(
                "Quivers' verified current QVR parser and source manifest "
                f"could not be loaded: {error}"
            ) from error
        language_factory = library.tree_sitter_qvr
        language_factory.argtypes = []
        language_factory.restype = ctypes.c_void_p
        language_ptr = language_factory()
        if not language_ptr:
            raise ParseError("the packaged qvr parser returned a null language")
        registry = AstParserRegistry()
        registry.override_grammar(
            name="qvr",
            extensions=["qvr"],
            language_ptr=language_ptr,
            node_types=(source_dir / "node-types.json").read_bytes(),
            grammar_json=(source_dir / "grammar.json").read_bytes(),
        )
        _GRAMMAR_LIBRARY = library
        _REGISTRY = registry
    return _REGISTRY


# ---------------------------------------------------------------------------
# tree-walking helpers
# ---------------------------------------------------------------------------


class NameUse(dx.Model):
    """How the walkers read one name token.

    Attributes
    ----------
    start, end : int
        The token's byte span.
    reference : str
        The text the token's reference part reads as: the flat name name
        resolution assigned, or the token's own spelling of that part.
    members : int
        How many trailing segments of the token select members of the
        referenced value (methods, postfix forms) rather than naming it.
    """

    start: int
    end: int
    reference: str
    members: int = 0


class NameView(dx.Model):
    """How the parse walkers read the names of one file.

    Name resolution decides, per token, which flat name a reference reads
    as and which trailing segments of a dotted token are member accesses.
    The walkers read every token through this view, so an ordinary walk
    produces a program whose references are already resolved.

    Attributes
    ----------
    uses : tuple[NameUse, ...]
        The tokens resolution decided something about, by start offset.
    line_offset : int
        Added to every line the walkers record, so the lines of the
        modules of one flat program do not overlap.
    opened : tuple[NameUse, ...]
        The bare labels of patterns and templates that an ``open`` or a
        selection list reads as an imported constructor, each with the
        constructor's flat name. A label reads as written, since a
        deduction's vocabulary takes the name first; the walkers record
        these beside the declaration that writes them.
    """

    uses: tuple[NameUse, ...] = ()
    line_offset: int = 0
    opened: tuple[NameUse, ...] = ()


class ParseTree:
    """Indexed view of a parsed panproto schema.

    The walkers read a file's concrete syntax through it: its vertices,
    fields, and source text, the latter through the name view name
    resolution sets (`set_view`).
    """

    def __init__(self, schema, source: bytes) -> None:
        self.schema = schema
        self.source = source
        self.vertices = {v.id: v for v in schema.vertices}
        self.children: dict[str, list] = {}
        for e in schema.edges:
            self.children.setdefault(e.src, []).append(e)
        self._consts: dict[str, dict[str, str]] = {}
        self._uses: dict[tuple[int, int], NameUse] = {}
        self._use_starts: list[int] = []
        self._use_list: list[NameUse] = []
        self._opened: tuple[NameUse, ...] = ()
        self.line_offset = 0
        # The byte offset each line starts at.
        self._line_starts = [0]
        self._line_starts.extend(match.end() for match in re.finditer(rb"\n", source))
        self._parents: dict[str, str] | None = None

    def set_view(self, view: NameView) -> None:
        """Read every later walk through ``view``.

        Parameters
        ----------
        view : NameView
            The resolved names and the line offset.
        """
        ordered = sorted(view.uses, key=lambda use: use.start)
        self._uses = {(use.start, use.end): use for use in ordered}
        self._use_list = ordered
        self._use_starts = [use.start for use in ordered]
        self.line_offset = view.line_offset
        self._opened = view.opened

    def opened_in(self, vid: str) -> tuple[tuple[str, str], ...]:
        """The opened labels a declaration writes.

        Parameters
        ----------
        vid : str
            The declaration's vertex.

        Returns
        -------
        tuple[tuple[str, str], ...]
            Each bare label within the vertex's span that an ``open`` reads
            as an imported constructor, as written, with the constructor's
            flat name, in source order and once each.
        """
        c = self.consts(vid)
        start = int(c["start-byte"])
        end = int(c["end-byte"])
        found: dict[str, str] = {}
        for use in sorted(self._opened, key=lambda item: item.start):
            if start <= use.start and use.end <= end:
                written = self.source[use.start : use.end].decode("utf-8")
                found.setdefault(written, use.reference)
        return tuple(found.items())

    def name_use(self, vid: str) -> NameUse | None:
        """The resolution of the name token spanning ``vid``, if any.

        Parameters
        ----------
        vid : str
            A vertex whose span is exactly one name token.

        Returns
        -------
        NameUse | None
            What resolution decided for the token, or ``None`` when it
            decided nothing (the token reads as written).
        """
        c = self.consts(vid)
        sb = c.get("start-byte")
        eb = c.get("end-byte")
        if sb is None or eb is None:
            return None
        return self._uses.get((int(sb), int(eb)))

    def consts(self, vid: str) -> dict[str, str]:
        c = self._consts.get(vid)
        if c is None:
            c = {item.sort: item.value for item in self.schema.constraints_for(vid)}
            self._consts[vid] = c
        return c

    def kind(self, vid: str) -> str:
        return self.vertices[vid].kind

    def text(self, vid: str) -> str:
        c = self.consts(vid)
        sb = c.get("start-byte")
        eb = c.get("end-byte")
        if self._use_list and sb is not None and eb is not None:
            return self._resolved_text(int(sb), int(eb))
        lit = c.get("literal-value")
        if lit is not None:
            return lit
        if sb is not None and eb is not None:
            return self.source[int(sb) : int(eb)].decode("utf-8")
        return ""

    def written(self, vid: str) -> str:
        """The source text of a vertex, its names as the file spells them.

        Parameters
        ----------
        vid : str
            The vertex.

        Returns
        -------
        str
            The text at its span.
        """
        span = self.consts(vid)
        return self.source[int(span["start-byte"]) : int(span["end-byte"])].decode(
            "utf-8"
        )

    def _resolved_text(self, start: int, end: int) -> str:
        """The source text of a span with every resolved name substituted."""
        first = bisect.bisect_left(self._use_starts, start)
        pieces: list[str] = []
        cursor = start
        for use in self._use_list[first:]:
            if use.start >= end:
                break
            if use.end > end:
                continue
            original = self.source[use.start : use.end].decode("utf-8")
            members = original.split(".")[len(original.split(".")) - use.members :]
            pieces.append(self.source[cursor : use.start].decode("utf-8"))
            pieces.append(
                ".".join((use.reference, *members)) if use.members else use.reference
            )
            cursor = use.end
        pieces.append(self.source[cursor:end].decode("utf-8"))
        return "".join(pieces)

    def line_col(self, vid: str) -> tuple[int, int]:
        c = self.consts(vid)
        sb = c.get("start-byte")
        if sb is None:
            return 0, 0
        return self.line_col_at(int(sb))

    def line_col_at(self, byte: int) -> tuple[int, int]:
        """The line and column of a byte offset in the source.

        Parameters
        ----------
        byte : int
            The offset.

        Returns
        -------
        tuple[int, int]
            The line, from 1 and past the view's line offset, and the
            column, from 0 in bytes. Only a line feed ends a line.
        """
        line = bisect.bisect_right(self._line_starts, byte)
        return line + self.line_offset, byte - self._line_starts[line - 1]

    def _sort_key(self, vid: str) -> int:
        sb = self.consts(vid).get("start-byte")
        return int(sb) if sb is not None else 0

    def positional(self, parent_id: str) -> list[str]:
        kids = [e.tgt for e in self.children.get(parent_id, []) if e.kind == "child_of"]
        kids.sort(key=self._sort_key)
        return kids

    def field(self, parent_id: str, name: str) -> str | None:
        for e in self.children.get(parent_id, []):
            if e.kind == name:
                return e.tgt
        if name == "docs":
            return self._wrapper_docs(parent_id)
        return None

    def _wrapper_docs(self, vid: str) -> str | None:
        """The doc comment written before ``export`` or ``meta``.

        A declaration's doc comment precedes the whole statement, so for a
        wrapped declaration it rides the wrapper.
        """
        if self._parents is None:
            self._parents = {
                edge.tgt: source
                for source, edges in self.children.items()
                for edge in edges
            }
        parent = self._parents.get(vid)
        if parent is None or self.kind(parent) not in (
            "exported_decl",
            "meta_decl",
            "implicit_decl",
        ):
            return None
        return self.field(parent, "docs")

    def fields(self, parent_id: str, name: str) -> list[str]:
        kids = [e.tgt for e in self.children.get(parent_id, []) if e.kind == name]
        kids.sort(key=self._sort_key)
        return kids


_Tree = ParseTree
"""The name the parse walkers use for `ParseTree`."""
