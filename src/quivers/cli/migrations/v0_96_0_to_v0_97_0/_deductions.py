"""What a released file shows of its own deductions' names.

The features that read names below a deduction (hidden helpers, reserved
vocabulary, the fold of the fact list) share one reading of the released
parse: the deductions the file declares, the labels their vocabularies may
contain, and whether every source of that vocabulary is in the file.
"""

from __future__ import annotations

from collections.abc import Iterator

from quivers.cli.migrations._common import SchemaView

__all__ = [
    "FileDeductions",
    "PROVIDED_MEMBERS",
    "RESERVED_MEMBERS",
    "parents",
    "subtree",
]

PROVIDED_MEMBERS = frozenset(
    {
        "BooleanOutcomes",
        "Certificate",
        "CertificatePath",
        "Chart",
        "Item",
        "Outcomes",
        "Proofs",
        "SpanProof",
        "Term",
        "W",
        "WeightedItems",
        "WitnessResult",
        "boolean_outcome_end",
        "boolean_outcome_entry",
        "chart_cons",
        "chart_nil",
        "closure",
        "collect",
        "goals",
        "outcome_end",
        "outcome_entry",
        "proof_end",
        "proof_entry",
        "run",
        "search",
        "settle",
        "show",
        "weighted_cons",
        "weighted_nil",
    }
)
"""The members the target names below every deduction: its families,
handlers and values. Every other declaration a deduction generates is
hidden at the target."""

RESERVED_MEMBERS: dict[str, str] = {
    "boolean_outcome_end": "Boolean outcome row end",
    "boolean_outcome_entry": "Boolean outcome row entry",
    "chart_cons": "chart cell",
    "chart_nil": "chart end",
    "closure": "query",
    "goals": "query",
    "outcome_end": "outcome row end",
    "outcome_entry": "outcome row entry",
    "proof_end": "proof row end",
    "proof_entry": "proof row entry",
    "run": "run entry",
    "show": "rendering of an item",
    "weighted_cons": "cell of the weighted fact list",
    "weighted_nil": "empty weighted fact list",
}
"""The provided values, which no vocabulary symbol may share a name with
at the target, each with what it is."""

_VOCABULARY_DECLARATIONS = frozenset(
    {"deduction_decl", "deduction_signature_decl", "lexicon_decl", "view_decl"}
)
"""The declarations whose labels a deduction's vocabulary can take."""

_SOURCES = {
    "deduction_extends": ("signatures", "name"),
    "deduction_lexicon_modules": ("lexicons", "name"),
    "deduction_refines": ("base", ""),
}
"""Each clause naming another declaration a vocabulary comes from, with the
edge to its entries and the edge from an entry to the name."""


def subtree(view: SchemaView, vid: str) -> Iterator[tuple[str, str, str]]:
    """Every edge below a vertex, as ``(parent, edge, child)``, in order.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The root vertex.

    Yields
    ------
    tuple[str, str, str]
        The parent vertex, the edge kind and the child vertex.
    """
    outgoing: dict[str, list[tuple[str, str]]] = {}
    for edge in view.schema.edges:
        outgoing.setdefault(edge.src, []).append((edge.kind, edge.tgt))
    stack = [vid]
    while stack:
        parent = stack.pop()
        edges = sorted(
            outgoing.get(parent, []),
            key=lambda item: int(view.consts(item[1]).get("start-byte", "0")),
        )
        for kind, child in edges:
            yield parent, kind, child
        stack.extend(reversed([item[1] for item in edges]))


def parents(view: SchemaView) -> dict[str, tuple[str, str]]:
    """Each vertex's parent and the edge from it.

    Parameters
    ----------
    view : SchemaView
        The parse.

    Returns
    -------
    dict[str, tuple[str, str]]
        The parent vertex and the edge kind, by child vertex.
    """
    return {edge.tgt: (edge.src, edge.kind) for edge in view.schema.edges}


class FileDeductions:
    """The deductions a released file declares, read off its parse.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    """

    def __init__(self, view: SchemaView) -> None:
        self.view = view
        declarations: dict[str, str] = {}
        self.deductions: dict[str, str] = {}
        for vid in view.top_level_decls():
            kind = view.kind(vid)
            if kind not in _VOCABULARY_DECLARATIONS:
                continue
            name = view.field(vid, "name")
            if name is None:
                continue
            declarations[view.text(name)] = vid
            if kind == "deduction_decl":
                self.deductions[view.text(name)] = vid
        self.labels: frozenset[str] = frozenset(
            view.text(edge[2])
            for vid in declarations.values()
            for edge in subtree(view, vid)
            if view.kind(edge[2]) == "identifier" and "." not in view.text(edge[2])
        )
        self._declarations = declarations
        self.closed: frozenset[str] = frozenset(
            name for name in self.deductions if self._closed(name, frozenset())
        )

    def _sources(self, vid: str) -> list[str] | None:
        """The declarations a vocabulary declaration takes labels from.

        Parameters
        ----------
        vid : str
            The declaration.

        Returns
        -------
        list[str] or None
            The names it extends, refines or takes lexicons from, or
            ``None`` when it reads a lexicon file, whose labels the parse
            does not show.
        """
        view = self.view
        found: list[str] = []
        for child in view.outgoing_vids(vid):
            kind = view.kind(child)
            if kind == "deduction_lexicon_from_file":
                return None
            if kind not in _SOURCES:
                continue
            entries, name_edge = _SOURCES[kind]
            for entry in view.fields(child, entries):
                name = view.field(entry, name_edge) if name_edge else entry
                if name is not None:
                    found.append(view.text(name))
        return found

    def _closed(self, name: str, seen: frozenset[str]) -> bool:
        """Whether every label a declaration may take is in the file.

        Parameters
        ----------
        name : str
            The declaration's name.
        seen : frozenset[str]
            The declarations being read, so a cycle stops.

        Returns
        -------
        bool
            Whether the declaration and every declaration it takes labels
            from are declared in the file without a lexicon file.
        """
        vid = self._declarations.get(name)
        if vid is None:
            return False
        if name in seen:
            return True
        sources = self._sources(vid)
        if sources is None:
            return False
        return all(self._closed(source, seen | {name}) for source in sources)
