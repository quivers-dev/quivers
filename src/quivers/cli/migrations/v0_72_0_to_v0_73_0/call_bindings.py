"""A drawn or called program's input labels are bound at the draw or the call.

At v0.72.0 the steps of a program drawn from (``let x <- program p(a)``)
or called (``let y <- p(a)``) read every name they used without binding it
from the caller by spelling: the caller's binding of a name spelled the
same, else a data input of the caller under that name. A call that passed
fewer arguments than the program's parameters passed the rest the same
way. At the target such a name, and such an unsupplied parameter, is an
input label of the program, which the draw or the call binds in its
bracket block to a name of the caller's scope or a number,
``let x <- program p(a) [W = weights]``; a bare label ``[W]`` is the pun
``W = W``. An unbound label is a check-time error, and so is a binding of
a name that is no input label.

Hop kind: rewriting. Every draw from a program of the file and every call
of one gets a bracket block of puns, one per input label in the order the
program first mentions it. A pun binds each label to the caller's name of
the same spelling, which is the name v0.72.0 resolved it to, so every
computation keeps its content hash. A draw or call of a program that reads
no label is not touched, and neither is a call of a computation.

The labels are read off the v0.72.0 parse. A program's input labels are the
names it mentions in a value position (a variable, a draw argument's value,
a subscript, the ``weights=`` and ``via=`` options of an observation) that it
neither takes as a parameter nor binds with a step or an index binder, and
that no declaration of the file declares; and, transitively, the labels of
every program it draws from or calls and of every scan it applies that it
does not itself bind. A call's labels are also the program's declared
parameters past the ones its arguments supply.

Probe: ``sample_step`` and ``call_step`` are unchanged; a draw from a
program that reads no label and a call of a computation parse at both
revisions to the same tree.

Keywords: none.

Cuts: a draw from a program that already carries a bracket block is
refused at the block, since at the target the block binds input labels; a
draw from a program the file does not declare is refused at the step,
since its labels cannot be read off the file.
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
from quivers.cli.migrations.v0_72_0_to_v0_73_0.scan_bindings import (
    _FileScans,
    _subtree,
)

__all__: list[str] = []

_VALUE_POSITIONS = frozenset(
    {
        ("let_var", "child_of"),
        ("named_draw_arg", "value"),
        ("bracket_index_arg", "name"),
        ("sample_step", "args"),
        ("observe_step", "args"),
        ("marginalize_step", "args"),
    }
)
"""The edges by which an identifier is read as a value inside a program."""

_BINDING_POSITIONS = frozenset(
    {
        ("let_step", "name"),
        ("sample_step", "vars"),
        ("observe_step", "vars"),
        ("marginalize_step", "var"),
        ("let_factor_binder", "var"),
        ("let_lambda", "param"),
        ("let_axis_binder", "name"),
        ("call_step", "vars"),
        ("var_tuple", "<child>"),
    }
)
"""The edges by which an identifier is bound inside a program."""

_PARAMETER_POSITIONS = frozenset(
    {
        ("program_decl", "params"),
        ("qiec_value_parameter", "name"),
        ("typed_program_param", "name"),
    }
)
"""The edges by which an identifier is a declared parameter of a program."""

_LABEL_OPTIONS = frozenset({"weights", "via"})
"""Option keys whose value names data the observation reads."""

_DECLARING = frozenset(
    {
        ("qiec_constructor_decl", "name"),
        ("constructor_decl", "name"),
        ("qiec_index_constructor", "name"),
        ("pattern_synonym_decl", "name"),
    }
)
"""Declarations nested in a top-level declaration whose names are not data."""


class _FilePrograms:
    """The input labels of a file's programs, read off its v0.72.0 parse.

    Parameters
    ----------
    view : SchemaView
        The parse.
    """

    def __init__(self, view: SchemaView) -> None:
        self.view = view
        self.scans = _FileScans(view)
        self.programs = self.scans.programs
        self.module_names = set(self.scans.module_names)
        for decl in view.top_level_decls():
            for parent, edge, child in _subtree(view, decl):
                if (view.kind(parent), edge) in _DECLARING and view.kind(
                    child
                ) == "identifier":
                    self.module_names.add(view.text(child))
        self._labels: dict[str, list[str]] = {}

    def parameters(self, name: str) -> list[str]:
        """A program's declared parameters, in order.

        Parameters
        ----------
        name : str
            The program.

        Returns
        -------
        list[str]
            The names of its domain parameters and its value parameters.
        """
        return [
            self.view.text(child)
            for parent, edge, child in _subtree(self.view, self.programs[name])
            if (self.view.kind(parent), edge) in _PARAMETER_POSITIONS
            and self.view.kind(child) == "identifier"
        ]

    def labels(self, name: str, seen: frozenset[str] = frozenset()) -> list[str]:
        """A program's input labels, in the order it first mentions them.

        Parameters
        ----------
        name : str
            The program.
        seen : frozenset[str]
            The programs whose labels are being read, so recursion stops.

        Returns
        -------
        list[str]
            The names it reads as values, and the labels of what it draws
            from, calls, and applies, that it neither binds nor takes as
            parameters and that the file does not declare.
        """
        cached = self._labels.get(name)
        if cached is not None:
            return cached
        if name in seen:
            return []
        view = self.view
        decl = self.programs[name]
        read: list[str] = []
        bound: set[str] = set(self.parameters(name))
        for parent, edge, child in _subtree(view, decl):
            kind = view.kind(child)
            position = (view.kind(parent), edge)
            if kind == "identifier" and position in _BINDING_POSITIONS:
                bound.add(view.text(child))
            elif kind == "identifier" and (
                position in _VALUE_POSITIONS or self._reads_option(parent, edge)
            ):
                read.append(view.text(child))
            elif kind == "sample_step":
                read.extend(self._step_labels(child, seen | {name}))
            elif kind == "call_step":
                read.extend(self.call_labels(child, seen | {name}))
        labels: list[str] = []
        for item in read:
            if (
                item not in bound
                and item not in self.module_names
                and item not in labels
            ):
                labels.append(item)
        self._labels[name] = labels
        return labels

    def _reads_option(self, parent: str, edge: str) -> bool:
        """Whether an identifier is the value of an option naming data.

        Parameters
        ----------
        parent : str
            The identifier's parent vertex.
        edge : str
            The edge from the parent to it.

        Returns
        -------
        bool
            ``True`` for the value of a ``weights=`` or ``via=`` option.
        """
        if self.view.kind(parent) != "option_entry" or edge != "value":
            return False
        key = self.view.field(parent, "key")
        return key is not None and self.view.text(key) in _LABEL_OPTIONS

    def _step_labels(self, step: str, seen: frozenset[str]) -> list[str]:
        """The labels a draw from a program or an apply step reads.

        Parameters
        ----------
        step : str
            The ``sample_step`` vertex.
        seen : frozenset[str]
            The programs whose labels are being read.

        Returns
        -------
        list[str]
            The drawn program's labels, or the applied scans' labels.
        """
        operation = self.view.field(step, "operation")
        morphism = self.view.field(step, "morphism")
        if operation is None or morphism is None:
            return []
        target = self.view.text(morphism)
        word = self.view.text(operation)
        if word == "program" and target in self.programs:
            return self.labels(target, seen)
        if word == "apply" and self.scans.scans(target):
            return self.scans.labels(target, step)
        return []

    def call_labels(self, step: str, seen: frozenset[str]) -> list[str]:
        """The labels a call of a program reads.

        Parameters
        ----------
        step : str
            The ``call_step`` vertex.
        seen : frozenset[str]
            The programs whose labels are being read.

        Returns
        -------
        list[str]
            The declared parameters its arguments leave unsupplied, then
            the program's labels; empty for a call of anything else.
        """
        call = self.view.field(step, "call")
        callee = self.view.field(call, "callee") if call is not None else None
        if call is None or callee is None:
            return []
        name = self.view.text(callee)
        if name not in self.programs:
            return []
        supplied = len(self.view.fields(call, "arguments"))
        return [*self.parameters(name)[supplied:], *self.labels(name, seen)]


def _after_arguments(view: SchemaView, owner: str, anchor: int) -> int:
    """The byte after the closing parenthesis of a step's arguments.

    Parameters
    ----------
    view : SchemaView
        The parse.
    owner : str
        The vertex whose children are the arguments.
    anchor : int
        The end of the last child before the closing parenthesis: the
        last argument, else the callee or its static arguments.

    Returns
    -------
    int
        The end of the first ``)`` after the anchor that precedes any
        comment, else the anchor.
    """
    found = [
        start + text.index(")") + 1
        for start, text in view.interstitials(owner)
        if start >= anchor
        and ")" in text
        and ("#" not in text or text.index(")") < text.index("#"))
    ]
    return min(found, default=anchor)


def _last_end(view: SchemaView, vids: list[str]) -> int:
    """The end of the last of some vertices.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vids : list[str]
        The vertices, at least one.

    Returns
    -------
    int
        The greatest end offset.
    """
    return max(view.span(vid)[1] for vid in vids)


def _collect(view: SchemaView) -> Iterator[Edit]:
    """Pun-bind the input labels of every draw from and call of a program.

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
        If a draw from a program carries a bracket block, or draws from a
        program the file does not declare.
    """
    programs = _FilePrograms(view)
    for program in programs.programs.values():
        for _, _, step in _subtree(view, program):
            kind = view.kind(step)
            if kind == "sample_step":
                yield from _draw_edit(view, programs, step)
            elif kind == "call_step":
                yield from _call_edit(view, programs, step)


def _draw_edit(view: SchemaView, programs: _FilePrograms, step: str) -> Iterator[Edit]:
    """The puns of one draw from a program.

    Parameters
    ----------
    view : SchemaView
        The parse.
    programs : _FilePrograms
        The file's programs.
    step : str
        A ``sample_step`` vertex.

    Yields
    ------
    Edit
        The insertion of the draw's puns, when it is a draw from a program
        that reads a label.

    Raises
    ------
    MigrationError
        If the draw carries a bracket block, or the program is not the
        file's.
    """
    operation = view.field(step, "operation")
    morphism = view.field(step, "morphism")
    if operation is None or morphism is None or view.text(operation) != "program":
        return
    name = view.text(morphism)
    if name not in programs.programs:
        raise refusal(
            view,
            view.span(step)[0],
            f"the draw from {name!r} runs a program this file does not declare, "
            "so the labels the draw binds cannot be read off the file",
            f"`[label = name, ...]` after `program {name}(...)` with each name "
            f"{name!r} reads without binding it",
        )
    options = view.field(step, "options")
    if options is not None:
        raise refusal(
            view,
            view.span(options)[0],
            f"the draw from {name!r} carries a bracket block, which binds the "
            "program's input labels",
            f"`program {name}(...) [label = name, ...]` binding each name "
            f"{name!r} reads without binding it",
        )
    labels = programs.labels(name)
    if not labels:
        return
    anchors = [morphism, *view.fields(step, "static_args"), *view.fields(step, "args")]
    position = _after_arguments(view, step, _last_end(view, anchors))
    yield insert_at(position, f" [{', '.join(labels)}]")


def _call_edit(view: SchemaView, programs: _FilePrograms, step: str) -> Iterator[Edit]:
    """The puns of one call of a program.

    Parameters
    ----------
    view : SchemaView
        The parse.
    programs : _FilePrograms
        The file's programs.
    step : str
        A ``call_step`` vertex.

    Yields
    ------
    Edit
        The insertion of the call's puns, when it calls a program that
        reads a label or whose parameters it leaves unsupplied.
    """
    call = view.field(step, "call")
    if call is None:
        return
    callee = view.field(call, "callee")
    if callee is None or view.text(callee) not in programs.programs:
        return
    labels = list(dict.fromkeys(programs.call_labels(step, frozenset())))
    if not labels:
        return
    anchors = [
        callee,
        *view.fields(call, "static_arguments"),
        *view.fields(call, "arguments"),
    ]
    position = _after_arguments(view, call, _last_end(view, anchors))
    yield insert_at(position, f" [{', '.join(labels)}]")


_HEAD = b"""object Row : FinSet 4
object Group : FinSet 2
object Val : Real 1

"""

_PART = b"""program part(tau : Real) : Row -> Val
    let effect : Group <- sample Normal(loc=0.0, scale=tau)
    let row_effect = effect[group_idx] * scale
    return row_effect

"""

_DRAWN = (
    _HEAD
    + _PART
    + b"""program caller : Row -> Val
    let scale <- sample Normal(loc=1.0, scale=0.1)
    let a <- program part(0.7) # the group effects
    observe y : Row <- Normal(loc=a, scale=1.0)
    return y
"""
)

_DRAWN_EXPECTED = _DRAWN.replace(
    b"program part(0.7) # the", b"program part(0.7) [group_idx, scale] # the"
)

_NESTED = (
    _HEAD
    + _PART
    + b"""program middle(tau : Real) : Row -> Val
    let b <- program part(tau)
    return b

program caller : Row -> Val
    let scale = 2.0
    let a <- program middle(0.7)
    return a
"""
)

_NESTED_EXPECTED = _NESTED.replace(
    b"program part(tau)\n", b"program part(tau) [group_idx, scale]\n"
).replace(b"program middle(0.7)\n", b"program middle(0.7) [group_idx, scale]\n")

_CLOSED = (
    _HEAD
    + b"""program part(tau : Real) : Row -> Val
    let effect : Group <- sample Normal(loc=0.0, scale=tau)
    return effect

program caller : Row -> Val
    let a <- program part(0.7)
    return a
"""
)

_COMPUTATION = b"""define double(x : Real) : Real !{} =
    return x + x

object Val : Real 1

program caller : Val -> Val
    let a <- sample Normal(loc=0.0, scale=1.0)
    let b <- double(a)
    return b
"""

_OPTIONS = (
    _HEAD
    + _PART
    + b"""program caller : Row -> Val
    let a <- program part(0.7) [over=Row]
    return a
"""
)

_FOREIGN = (
    _HEAD
    + b"""program caller : Row -> Val
    let a <- program elsewhere(0.7)
    return a
"""
)


FEATURE = Feature(
    name="call_bindings",
    file_collectors=(_collect,),
    probes=(
        IdentityProbe(name="draw-reading-no-label", source=_CLOSED),
        IdentityProbe(name="call-of-a-computation", source=_COMPUTATION),
    ),
    rewrites=(
        RewriteExample(
            name="captured-and-free-names-of-a-draw",
            source=_DRAWN,
            expected=_DRAWN_EXPECTED,
        ),
        RewriteExample(
            name="labels-of-a-nested-draw",
            source=_NESTED,
            expected=_NESTED_EXPECTED,
        ),
    ),
    cuts=(
        Cut(
            name="bracket-block-on-a-program-draw",
            source=_OPTIONS,
            line=11,
            column=32,
            replacement=(
                "`program part(...) [label = name, ...]` binding each name 'part' "
                "reads without binding it"
            ),
        ),
        Cut(
            name="program-not-in-the-file",
            source=_FOREIGN,
            line=6,
            column=5,
            replacement=(
                "`[label = name, ...]` after `program elsewhere(...)` with each "
                "name 'elsewhere' reads without binding it"
            ),
        ),
    ),
)
