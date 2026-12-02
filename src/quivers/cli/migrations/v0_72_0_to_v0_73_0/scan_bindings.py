"""A scan's free data labels and its initial state are bound at the apply step.

At v0.72.0 a scan's cell read every name it used without binding it (a
free data name such as a transition matrix ``W`` or a noise scale ``q``)
from the scanning program by spelling: the program's binding of a name
spelled the same before the scan, else a data input of the program under
that name. ``scan(cell, init=h0)`` likewise started from whatever the
scanning program had bound as ``h0``. At the target the scan's free data
names and its ``init=`` name are input labels of the definition, and the
apply step that runs it binds each label to an expression of the applying
program's scope, ``let h <- apply run_all [W = W, h0 = start]``; a bare
label ``[W]`` is the pun ``W = W``. An unbound label is a check-time
error, and so is a binding no scan of the step reads.

Hop kind: rewriting. Every ``apply`` step whose definition runs a scan
gets a bracket block of puns, one per free data label of the scans' cells
and one per ``init=`` label that is not ``zeros`` or ``learned``, in the
order the definition and its cells first mention them. A pun binds each
label to the scanning program's name of the same spelling, which is the
name v0.72.0 resolved it to, so every computation keeps its content hash.
A step whose definition runs no scan, or whose scans read no label, is
not touched.

The labels are read off the v0.72.0 parse. The cells of a definition are
the programs named inside its ``scan(...)`` forms, following definitions
it names through ``>>``, ``fan``, and ``@``. A cell's free data labels are
the names it mentions in a value position (a variable, a draw argument's
value, a subscript, the ``weights=`` option of an observation) that it
neither takes as a parameter nor binds with a step or an index binder, and
that no top-level declaration of the file declares.

Probe: ``sample_step`` is unchanged; an apply step without a bracket
block parses at both revisions to the same tree (an apply step of a
definition that runs no scan, and of a scan whose cell reads nothing),
and ``option_block`` and ``option_entry`` are unchanged.

Keywords: none.

Cuts: an apply step of a scanning definition that already carries a
bracket block is refused at the block, since at the target the block
binds input labels; the definition of a scan whose cell the file does not
declare is refused at the apply step, since its labels cannot be read off
the file.
"""

from __future__ import annotations

from collections.abc import Iterator

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    insert_at,
    refusal,
)

__all__: list[str] = []

_DEFINITION_KINDS = frozenset({"define_decl", "let_decl"})
_VALUE_POSITIONS = frozenset(
    {
        ("let_var", "child_of"),
        ("named_draw_arg", "value"),
        ("bracket_index_arg", "name"),
        ("sample_step", "args"),
        ("observe_step", "args"),
        ("marginalize_step", "args"),
        ("call_step", "args"),
    }
)
"""The edges by which an identifier is read as a value inside a cell."""

_BINDING_POSITIONS = frozenset(
    {
        ("let_step", "name"),
        ("sample_step", "vars"),
        ("observe_step", "vars"),
        ("marginalize_step", "var"),
        ("let_factor_binder", "var"),
        ("call_step", "vars"),
        ("program_decl", "params"),
    }
)
"""The edges by which an identifier is bound inside a cell."""

_FIXED_INITS = frozenset({"zeros", "learned"})


def _subtree(view: SchemaView, vid: str) -> Iterator[tuple[str, str, str]]:
    """Every vertex under one, with its parent and the edge that reaches it.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The root vertex.

    Yields
    ------
    tuple[str, str, str]
        The parent vertex, the edge kind, and the child vertex, in
        document order.
    """
    for edge, child in view.body_children(vid, frozenset()):
        yield vid, edge, child
        yield from _subtree(view, child)


def _declared_name(view: SchemaView, vid: str) -> list[str]:
    """The names a top-level declaration declares.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The declaration.

    Returns
    -------
    list[str]
        The texts of its ``name`` and ``names`` fields.
    """
    return [
        view.text(target)
        for field in ("name", "names")
        for target in view.fields(vid, field)
        if view.kind(target) == "identifier"
    ]


class _FileScans:
    """The scans of a file's definitions, read off its v0.72.0 parse.

    Parameters
    ----------
    view : SchemaView
        The parse.
    """

    def __init__(self, view: SchemaView) -> None:
        self.view = view
        self.programs: dict[str, str] = {}
        self.definitions: dict[str, str] = {}
        self.module_names: set[str] = set()
        for decl in view.top_level_decls():
            kind = view.kind(decl)
            names = _declared_name(view, decl)
            self.module_names.update(names)
            if kind == "program_decl" and names:
                self.programs[names[0]] = decl
            elif kind in _DEFINITION_KINDS and names:
                value = view.field(decl, "value")
                if value is not None:
                    self.definitions[names[0]] = value

    def scans(self, name: str, seen: frozenset[str] = frozenset()) -> list[str]:
        """The ``scan_expr`` vertices a definition runs, in document order.

        Parameters
        ----------
        name : str
            The definition.
        seen : frozenset[str]
            The definitions already being followed, so a cycle stops.

        Returns
        -------
        list[str]
            Its scans and those of every definition it names.
        """
        value = self.definitions.get(name)
        if value is None or name in seen:
            return []
        found: list[str] = []
        stack = [value]
        while stack:
            vid = stack.pop(0)
            kind = self.view.kind(vid)
            if kind == "scan_expr":
                found.append(vid)
                continue
            if kind == "expr_ident":
                found.extend(self.scans(self.view.text(vid).strip(), seen | {name}))
                continue
            stack.extend(
                child for _, child in self.view.body_children(vid, frozenset())
            )
        return found

    def cells(self, scan: str) -> list[str]:
        """The programs a scan names as its cell.

        Parameters
        ----------
        scan : str
            The ``scan_expr`` vertex.

        Returns
        -------
        list[str]
            The names of the programs under its ``inner`` field.
        """
        inner = self.view.field(scan, "inner")
        if inner is None:
            return []
        names = [
            self.view.text(child)
            for _, _, child in _subtree(self.view, inner)
            if self.view.kind(child) == "identifier"
        ]
        if self.view.kind(inner) == "identifier":
            names.insert(0, self.view.text(inner))
        # A name the file declares as anything but a program or a
        # definition (a morphism composed before the cell) reads no label.
        return [
            name
            for name in names
            if name not in self.definitions
            and (name in self.programs or name not in self.module_names)
        ]

    def free_labels(self, cell: str) -> list[str]:
        """The free data labels of a cell, in the order it first reads them.

        Parameters
        ----------
        cell : str
            The program.

        Returns
        -------
        list[str]
            The names it reads as values that it does not bind and that no
            top-level declaration declares.
        """
        decl = self.programs[cell]
        read: list[str] = []
        bound: set[str] = set()
        for parent, edge, child in _subtree(self.view, decl):
            if self.view.kind(child) != "identifier":
                continue
            position = (self.view.kind(parent), edge)
            if position in _BINDING_POSITIONS:
                bound.add(self.view.text(child))
            elif position in _VALUE_POSITIONS or self._reads_weights(parent, edge):
                read.append(self.view.text(child))
        labels: list[str] = []
        for name in read:
            if (
                name not in bound
                and name not in self.module_names
                and name not in labels
            ):
                labels.append(name)
        return labels

    def _reads_weights(self, parent: str, edge: str) -> bool:
        """Whether an identifier is the value of an observation's weights.

        Parameters
        ----------
        parent : str
            The identifier's parent vertex.
        edge : str
            The edge from the parent to it.

        Returns
        -------
        bool
            ``True`` for the value of a ``weights=`` option, which names
            the per-row weights the observation reads; every other
            option value is a keyword, an object, or an index map.
        """
        if self.view.kind(parent) != "option_entry" or edge != "value":
            return False
        key = self.view.field(parent, "key")
        return key is not None and self.view.text(key) == "weights"

    def labels(self, definition: str, step: str) -> list[str]:
        """The labels an apply step of a definition binds.

        Parameters
        ----------
        definition : str
            The applied definition.
        step : str
            The ``sample_step`` vertex, to locate a refusal.

        Returns
        -------
        list[str]
            The free data labels of its scans' cells, then each scan's
            ``init=`` label, without repeats.

        Raises
        ------
        MigrationError
            If a scan's cell is not a program of the file.
        """
        labels: list[str] = []
        for scan in self.scans(definition):
            cells = self.cells(scan)
            for cell in cells:
                if cell not in self.programs:
                    raise refusal(
                        self.view,
                        self.view.span(step)[0],
                        f"the scan of {definition!r} runs {cell!r}, which this "
                        "file does not declare, so the labels the apply step "
                        "binds cannot be read off the file",
                        f"`[label = name, ...]` after `apply {definition}` with "
                        f"each free data name of {cell!r}",
                    )
                labels.extend(
                    label for label in self.free_labels(cell) if label not in labels
                )
            init = self.view.field(scan, "init")
            if init is not None:
                text = self.view.text(init).strip()
                if text not in _FIXED_INITS and text not in labels:
                    labels.append(text)
        return labels


def _closing_position(view: SchemaView, step: str, morphism: str) -> int:
    """The byte after the applied definition's name and its arguments.

    Parameters
    ----------
    view : SchemaView
        The parse.
    step : str
        The ``sample_step`` vertex.
    morphism : str
        Its ``morphism`` identifier.

    Returns
    -------
    int
        The end of the closing ``)`` of the step's arguments, when it has
        any, else the end of the name.
    """
    end = view.span(morphism)[1]
    closing = [
        start + text.index(")") + 1
        for start, text in view.interstitials(step)
        if start >= end and ")" in text
    ]
    return max(closing, default=end)


def _collect(view: SchemaView) -> Iterator[Edit]:
    """Pun-bind the labels of every apply step that runs a scan.

    Parameters
    ----------
    view : SchemaView
        The v0.72.0 parse.

    Yields
    ------
    Edit
        One insertion of ``[label, ...]`` per such step.

    Raises
    ------
    MigrationError
        If such a step already carries a bracket block, or a scan's cell
        is not a program of the file.
    """
    scans = _FileScans(view)
    for program in scans.programs.values():
        for _, _, step in _subtree(view, program):
            if view.kind(step) != "sample_step":
                continue
            operation = view.field(step, "operation")
            morphism = view.field(step, "morphism")
            if operation is None or morphism is None or view.text(operation) != "apply":
                continue
            definition = view.text(morphism)
            if not scans.scans(definition):
                continue
            options = view.field(step, "options")
            if options is not None:
                raise refusal(
                    view,
                    view.span(options)[0],
                    f"the apply step of {definition!r} carries a bracket block, "
                    "which binds the definition's input labels",
                    "the step's options on a separate draw, and bind the labels "
                    f"with `apply {definition} [label = name, ...]`",
                )
            labels = scans.labels(definition, step)
            if labels:
                yield insert_at(
                    _closing_position(view, step, morphism),
                    f" [{', '.join(labels)}]",
                )


_HEAD = b"""object Hid : Real 2
object Obs : Real 1

"""

_CAPTURED = (
    _HEAD
    + b"""program cell(x, h) : Obs * Hid -> Hid
    let k = W * h
    let s <- sample Normal(loc=k, scale=0.5)
    observe o <- Normal(loc=s, scale=1.0)
    return s

define run_all = scan(cell, init=h0)

program prog : Obs -> Hid
    let W <- sample Normal(loc=0.0, scale=1.0)
    let h0 <- sample Normal(loc=0.0, scale=1.0)
    let h <- apply run_all
    return h
"""
)

_CAPTURED_EXPECTED = _CAPTURED.replace(
    b"let h <- apply run_all\n", b"let h <- apply run_all [W, h0]\n"
)

_ARGUMENTS = (
    _HEAD
    + b"""program cell(x, h) : Obs * Hid -> Hid
    let s <- sample Normal(loc=h, scale=q)
    return s

define states = scan(cell, outputs=all)
define scored = states >> scan(cell)

program prog : Obs -> Hid
    let q = 0.5
    let out <- apply scored(x) # every state
    return out
"""
)

_ARGUMENTS_EXPECTED = _ARGUMENTS.replace(
    b"apply scored(x) # every", b"apply scored(x) [q] # every"
)

_NO_SCAN = b"""object Obs : Real 1
morphism prior : Obs -> Obs [role=kernel] ~ Normal
morphism likelihood : Obs -> Obs [role=kernel] ~ Normal
define chain = prior >> likelihood

program prog : Obs -> Obs
    let x <- apply chain
    return x
"""

_CLOSED_CELL = (
    _HEAD
    + b"""program cell(x, h) : Obs * Hid -> Hid
    let s <- sample Normal(loc=h, scale=0.5)
    return s

define run_all = scan(cell, init=zeros)

program prog : Obs -> Hid
    let h <- apply run_all
    return h
"""
)

_OPTIONS = (
    _HEAD
    + b"""program cell(x, h) : Obs * Hid -> Hid
    let s <- sample Normal(loc=h, scale=q)
    return s

define run_all = scan(cell)

program prog : Obs -> Hid
    let h <- apply run_all [q=0.5]
    return h
"""
)

_FOREIGN_CELL = (
    _HEAD
    + b"""define run_all = scan(elsewhere)

program prog : Obs -> Hid
    let h <- apply run_all
    return h
"""
)


FEATURE = Feature(
    name="scan_bindings",
    file_collectors=(_collect,),
    probes=(
        IdentityProbe(name="apply-without-scan", source=_NO_SCAN),
        IdentityProbe(name="scan-reading-no-label", source=_CLOSED_CELL),
    ),
    rewrites=(
        RewriteExample(
            name="captured-name-and-initial-state",
            source=_CAPTURED,
            expected=_CAPTURED_EXPECTED,
        ),
        RewriteExample(
            name="arguments-and-a-composed-definition",
            source=_ARGUMENTS,
            expected=_ARGUMENTS_EXPECTED,
        ),
    ),
    cuts=(
        Cut(
            name="bracket-block-on-a-scanning-apply",
            source=_OPTIONS,
            line=11,
            column=28,
            replacement=(
                "the step's options on a separate draw, and bind the labels "
                "with `apply run_all [label = name, ...]`"
            ),
        ),
        Cut(
            name="cell-not-in-the-file",
            source=_FOREIGN_CELL,
            line=7,
            column=5,
            replacement=(
                "`[label = name, ...]` after `apply run_all` with each free "
                "data name of 'elsewhere'"
            ),
        ),
    ),
)
