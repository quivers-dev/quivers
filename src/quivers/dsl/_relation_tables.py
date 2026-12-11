"""Read a relation's arcs from a table: a lexicon, a vocabulary, a machine.

``relation R [algebra=A] from "PATH"`` reads a tab-separated (``.tsv``) or
comma-separated (``.csv``) file with a header row, relative to the
module's file. Its body names the tapes and one clause:

* ``entries [words=(c0, c1, ...), weight=c, normalize=true, reading=split]``
  builds one accepting path per row. Arc ``i`` of a row's path carries
  symbol ``i`` of each tape's word, or the empty label past the word's end;
  rows share their longest common prefix (a trie whose root, state 0, is
  the one initial state), arcs are created in row order, and the row's
  weight is the final weight of its last state.
* ``arcs [source=c, target=c, labels=(c, ...), weight=c, initial=S, final=S]``
  reads one arc per row, in row order. States are named by the text of
  their cells and numbered with the initial states first, then by first
  appearance. A row whose target cell is empty is a final weight of its
  source state; ``initial`` and ``final`` name states whose weight is one.

A weight column holds constants in the relation's algebra (a probability
for Markov, a log weight for LogProb); ``weight=name(c)`` instead reads
weight names, each a scalar field of the weights record. Without a weight
option every entry or arc weighs one. The file's BLAKE3 digest is checked
against the pin written after the path (``@blake3:HEX``), and the
expansion it yields enters the relation's content identity.
"""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
import re

from quivers.dsl._relation_expansion import (
    ExpandedRelation,
    RelationArc,
    RelationExpansionError,
    RelationMark,
    WeightField,
    WeightSlot,
    constant_slot,
)
from quivers.dsl.ast_nodes import (
    OptionCall,
    OptionName,
    OptionString,
    OptionTuple,
    OptionValue,
    QiecRelationDecl,
    QiecRelationTable,
)
from quivers.qiec._symbol_codes import decode
from quivers.qiec.content_hash import content_digest

_DELIMITERS = {".tsv": "\t", ".csv": ","}
_PIN = re.compile(r"@(?P<algorithm>[a-z][a-z0-9]*):(?P<digest>[0-9a-f]+)")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY_OPTIONS = frozenset({"words", "weight", "normalize", "reading"})
_ARC_OPTIONS = frozenset({"source", "target", "labels", "weight", "initial", "final"})

type Symbols = tuple[str, ...]


class _Table:
    """The rows of a relation's file, with located refusals."""

    def __init__(self, declaration: QiecRelationDecl, path: Path, data: bytes) -> None:
        self.declaration = declaration
        self.path = path
        delimiter = _DELIMITERS[path.suffix]
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise self.error(f"is not UTF-8 text: {error}") from error
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
        if not rows:
            raise self.error("has no header row")
        self.header = rows[0]
        self.rows = rows[1:]
        for number, row in enumerate(self.rows, start=2):
            if len(row) != len(self.header):
                raise self.error(
                    f"row {number} has {len(row)} cells and the header has "
                    f"{len(self.header)}"
                )

    def error(self, message: str) -> RelationExpansionError:
        return RelationExpansionError(
            f"{self.path.name} {message}", self.declaration.line, self.declaration.col
        )

    def column(self, name: str) -> int:
        try:
            return self.header.index(name)
        except ValueError:
            raise self.error(
                f"has no column {name!r}; its columns are "
                + ", ".join(repr(item) for item in self.header)
            ) from None

    def cells(self, name: str) -> list[str]:
        index = self.column(name)
        return [row[index] for row in self.rows]


def _names(value: OptionValue, key: str, where: _Table) -> tuple[str, ...]:
    if isinstance(value, OptionName | OptionString):
        return (value.value,)
    if isinstance(value, OptionTuple):
        return tuple(
            item.value
            for item in value.items
            if isinstance(item, OptionName | OptionString)
        )
    raise where.error(f"option {key} names columns or states, as `{key}=(a, b)`")


def _options(
    clause: QiecRelationTable, known: frozenset[str]
) -> dict[str, OptionValue]:
    options: dict[str, OptionValue] = {}
    for entry in clause.options:
        if entry.key not in known:
            raise RelationExpansionError(
                f"{clause.form} takes the options {', '.join(sorted(known))}; "
                f"{entry.key!r} is not one",
                entry.line or clause.line,
                entry.col or clause.col,
            )
        if entry.key in options:
            raise RelationExpansionError(
                f"option {entry.key} is given twice", entry.line, entry.col
            )
        options[entry.key] = entry.value
    return options


def _flag(value: OptionValue | None, key: str, table: _Table) -> bool:
    if value is None:
        return False
    if isinstance(value, OptionName) and value.value in ("true", "false"):
        return value.value == "true"
    raise table.error(f"option {key} is true or false")


class _Weights:
    """The weight of each row: a constant, a weight name, or one."""

    def __init__(
        self,
        value: OptionValue | None,
        table: _Table,
        algebra: str,
        normalize: bool,
    ) -> None:
        self.table = table
        self.algebra = algebra
        self.unit = 1.0 if algebra == "markov" else 0.0
        self.slots: dict[str, WeightSlot] = {}
        self.fields: dict[str, WeightField] = {}
        self.names: list[str]
        if value is None:
            if normalize:
                raise table.error("normalize=true needs a weight column")
            self.names = [self.constant(self.unit)] * len(table.rows)
            return
        if isinstance(value, OptionCall):
            if value.func != "name" or len(value.args) != 1:
                raise table.error(
                    "weight is a column, or name(COLUMN) for weight names"
                )
            if normalize:
                raise table.error(
                    "normalize=true divides constant weights; the weights of "
                    "name(...) are fields of the weights record"
                )
            column = _names(value.args[0], "weight", table)[0]
            self.names = []
            for number, cell in enumerate(table.cells(column), start=2):
                if not _NAME.fullmatch(cell):
                    raise table.error(
                        f"row {number}, column {column!r}: {cell!r} is not a weight "
                        "name (a letter or underscore, then letters, digits, or "
                        "underscores)"
                    )
                self.fields.setdefault(
                    cell,
                    WeightField(
                        name=cell,
                        line=table.declaration.line,
                        col=table.declaration.col,
                    ),
                )
                self.slots.setdefault(cell, WeightSlot(name=cell, field=cell))
                self.names.append(cell)
            return
        column = _names(value, "weight", table)[0]
        numbers: list[float] = []
        for number, cell in enumerate(table.cells(column), start=2):
            try:
                weight = float(cell)
            except ValueError:
                raise table.error(
                    f"row {number}, column {column!r}: {cell!r} is not a number"
                ) from None
            if not math.isfinite(weight):
                raise table.error(
                    f"row {number}, column {column!r}: {cell!r} is not finite"
                )
            if algebra == "markov" and weight < 0:
                raise table.error(
                    f"row {number}, column {column!r}: {cell} is negative, and a "
                    "Markov weight is a nonnegative real"
                )
            numbers.append(weight)
        if normalize:
            numbers = self.normalized(numbers, column)
        self.names = [self.constant(weight) for weight in numbers]

    def normalized(self, numbers: list[float], column: str) -> list[float]:
        if self.algebra == "markov":
            total = math.fsum(numbers)
            if total <= 0:
                raise self.table.error(
                    f"column {column!r} sums to {total}, which normalize=true "
                    "cannot divide by"
                )
            return [weight / total for weight in numbers]
        if not numbers:
            return numbers
        peak = max(numbers)
        total = peak + math.log(
            math.fsum(math.exp(weight - peak) for weight in numbers)
        )
        return [weight - total for weight in numbers]

    def constant(self, value: float) -> str:
        name = constant_slot(value)
        self.slots.setdefault(name, WeightSlot(name=name, field=None, constant=value))
        return name


def _symbols(
    alphabets: tuple[Symbols | None, ...], table: _Table
) -> list[dict[str, int]]:
    tables: list[dict[str, int]] = []
    for tape, symbols in enumerate(alphabets):
        if symbols is None:
            alphabet = table.declaration.tapes[tape].alphabet
            raise table.error(
                f"is read over named symbols, and tape {tape}'s alphabet "
                f"{alphabet!r} is numbered; declare it as an enumerated object"
            )
        tables.append({symbol: index for index, symbol in enumerate(symbols)})
    return tables


def _entries(
    clause: QiecRelationTable,
    table: _Table,
    alphabets: tuple[Symbols | None, ...],
) -> ExpandedRelation:
    declaration = table.declaration
    options = _options(clause, _ENTRY_OPTIONS)
    if "words" not in options:
        raise table.error("needs words=(...), one column per tape")
    columns = _names(options["words"], "words", table)
    tapes = len(declaration.tapes)
    if len(columns) != tapes:
        raise table.error(
            f"lists {len(columns)} word column(s) for a relation with {tapes} tape(s)"
        )
    readings = _names(
        options.get("reading", OptionName(value="split")), "reading", table
    )
    if len(readings) == 1:
        readings = readings * tapes
    if len(readings) != tapes or any(
        item not in ("split", "text") for item in readings
    ):
        raise table.error(
            "reading is split or text, or one of them per tape as reading=(split, text)"
        )
    tables = _symbols(alphabets, table)
    weights = _Weights(
        options.get("weight"),
        table,
        declaration.algebra,
        _flag(options.get("normalize"), "normalize", table),
    )
    cells = [table.cells(column) for column in columns]
    unit = weights.constant(weights.unit)
    children: dict[tuple[int, tuple[int | None, ...]], int] = {}
    arcs: list[RelationArc] = []
    finals: dict[int, int] = {}
    final: list[RelationMark] = []
    states = 1
    for row in range(len(table.rows)):
        number = row + 2
        words: list[tuple[int, ...]] = []
        for tape in range(tapes):
            cell = cells[tape][row]
            if readings[tape] == "split":
                pieces = cell.split()
                for piece in pieces:
                    if piece not in tables[tape]:
                        # a cell that spells symbols without spaces reads
                        # with reading=text; say so when it would
                        hint = (
                            "; the cell spells a word of its symbols, which "
                            "reading=text reads"
                            if not isinstance(decode(cell, tables[tape]), int)
                            else ""
                        )
                        raise table.error(
                            f"row {number}, column {columns[tape]!r}: symbol "
                            f"{piece!r} is not in {declaration.tapes[tape].alphabet!r}"
                            f"{hint}"
                        )
                words.append(tuple(tables[tape][piece] for piece in pieces))
            else:
                decoded = decode(cell, tables[tape])
                if isinstance(decoded, int):
                    raise table.error(
                        f"row {number}, column {columns[tape]!r}: {cell!r} has a "
                        f"symbol outside {declaration.tapes[tape].alphabet!r} at "
                        f"position {decoded}"
                    )
                words.append(decoded)
        state = 0
        for position in range(max((len(word) for word in words), default=0)):
            labels = tuple(
                word[position] if position < len(word) else None for word in words
            )
            key = (state, labels)
            child = children.get(key)
            if child is None:
                child = states
                states += 1
                children[key] = child
                arcs.append(
                    RelationArc(source=state, target=child, labels=labels, slot=unit)
                )
            state = child
        if state in finals:
            raise table.error(f"row {number} repeats the entry of row {finals[state]}")
        finals[state] = number
        final.append(RelationMark(state=state, slot=weights.names[row]))
    return ExpandedRelation(
        n_states=states,
        state_names=tuple(map(str, range(states))),
        arcs=tuple(arcs),
        initial=(RelationMark(state=0, slot=unit),),
        final=tuple(final),
        slots=weights.slots,
        fields=weights.fields,
    )


def _arcs(
    clause: QiecRelationTable,
    table: _Table,
    alphabets: tuple[Symbols | None, ...],
) -> ExpandedRelation:
    declaration = table.declaration
    options = _options(clause, _ARC_OPTIONS)
    for key in ("source", "target", "labels"):
        if key not in options:
            raise table.error(f"needs {key}=..., naming its column")
    sources = table.cells(_names(options["source"], "source", table)[0])
    targets = table.cells(_names(options["target"], "target", table)[0])
    label_columns = _names(options["labels"], "labels", table)
    tapes = len(declaration.tapes)
    if len(label_columns) != tapes:
        raise table.error(
            f"lists {len(label_columns)} label column(s) for a relation with "
            f"{tapes} tape(s)"
        )
    tables = _symbols(alphabets, table)
    labels = [table.cells(column) for column in label_columns]
    weights = _Weights(options.get("weight"), table, declaration.algebra, False)
    unit = weights.constant(weights.unit)
    numbers: dict[str, int] = {}
    first_row: dict[str, int] = {}

    def state(name: str, row: int) -> int:
        if name not in numbers:
            numbers[name] = len(numbers)
            first_row[name] = row
        return numbers[name]

    initial_names = (
        _names(options["initial"], "initial", table) if "initial" in options else ()
    )
    final_names = _names(options["final"], "final", table) if "final" in options else ()
    initial = [RelationMark(state=state(name, 0), slot=unit) for name in initial_names]
    if not initial:
        raise table.error("needs initial=STATE, naming its initial state")
    arcs: list[RelationArc] = []
    final: list[RelationMark] = []
    finals: dict[int, int] = {}
    for row, (source, target) in enumerate(zip(sources, targets, strict=True)):
        number = row + 2
        origin = state(source, number)
        if not target:
            if origin in finals:
                raise table.error(
                    f"row {number} repeats the final weight of {source!r} "
                    f"(row {finals[origin]})"
                )
            finals[origin] = number
            final.append(RelationMark(state=origin, slot=weights.names[row]))
            continue
        word: list[int | None] = []
        for tape in range(tapes):
            cell = labels[tape][row]
            if not cell:
                word.append(None)
                continue
            if cell not in tables[tape]:
                raise table.error(
                    f"row {number}, column {label_columns[tape]!r}: symbol "
                    f"{cell!r} is not in {declaration.tapes[tape].alphabet!r}"
                )
            word.append(tables[tape][cell])
        arcs.append(
            RelationArc(
                source=origin,
                target=state(target, number),
                labels=tuple(word),
                slot=weights.names[row],
            )
        )
    for name in final_names:
        index = state(name, 0)
        if index in finals:
            raise table.error(
                f"{name!r} is named final and has a final weight in row {finals[index]}"
            )
        finals[index] = 0
        final.append(RelationMark(state=index, slot=unit))
    _check_trim(numbers, first_row, initial, arcs, final, table)
    return ExpandedRelation(
        n_states=len(numbers),
        state_names=tuple(numbers),
        arcs=tuple(arcs),
        initial=tuple(initial),
        final=tuple(final),
        slots=weights.slots,
        fields=weights.fields,
    )


def _check_trim(
    numbers: dict[str, int],
    first_row: dict[str, int],
    initial: list[RelationMark],
    arcs: list[RelationArc],
    final: list[RelationMark],
    table: _Table,
) -> None:
    forward: dict[int, list[int]] = {}
    backward: dict[int, list[int]] = {}
    for arc in arcs:
        forward.setdefault(arc.source, []).append(arc.target)
        backward.setdefault(arc.target, []).append(arc.source)

    def closure(start: list[int], edges: dict[int, list[int]]) -> set[int]:
        seen = set(start)
        pending = list(start)
        while pending:
            for item in edges.get(pending.pop(), ()):
                if item not in seen:
                    seen.add(item)
                    pending.append(item)
        return seen

    reached = closure([mark.state for mark in initial], forward)
    useful = closure([mark.state for mark in final], backward)
    for name, index in numbers.items():
        where = (
            "named in the clause"
            if first_row[name] == 0
            else f"first in row {first_row[name]}"
        )
        if index not in reached:
            raise table.error(
                f"state {name!r} ({where}) is not reachable from an initial state"
            )
        if index not in useful:
            raise table.error(f"state {name!r} ({where}) cannot reach a final state")


def _pin(text: str, declaration: QiecRelationDecl) -> tuple[str, str]:
    match = _PIN.fullmatch(text)
    if match is None:
        raise RelationExpansionError(
            f"malformed content pin {text!r}", declaration.line, declaration.col
        )
    return match["algorithm"], match["digest"]


def table_path(declaration: QiecRelationDecl, file_path: str) -> Path:
    """The file a table-backed relation reads.

    Parameters
    ----------
    declaration : QiecRelationDecl
        The relation.
    file_path : str
        The module's file.

    Returns
    -------
    Path
        The path written after ``from``, relative to the module's
        directory unless it is absolute.

    Raises
    ------
    RelationExpansionError
        If the path is relative and the module has no file.
    """
    assert declaration.source is not None
    written = Path(declaration.source)
    if written.is_absolute():
        return written
    module = Path(file_path)
    if not module.is_file():
        raise RelationExpansionError(
            f"relation {declaration.name!r} reads {declaration.source!r} relative to "
            "its module's file, and this module was not read from a file; write an "
            "absolute path",
            declaration.line,
            declaration.col,
        )
    return module.resolve().parent / written


def table_layout(declaration: QiecRelationDecl) -> ExpandedRelation:
    """The shape of a table-backed relation without reading its file.

    Tooling that names a relation's generated members needs only its
    tapes, which the declaration states.

    Parameters
    ----------
    declaration : QiecRelationDecl
        The relation.

    Returns
    -------
    ExpandedRelation
        One state and no arcs, marks, or weights.
    """
    return ExpandedRelation(
        n_states=1,
        state_names=("0",),
        arcs=(),
        initial=(),
        final=(),
        slots={},
        fields={},
    )


def expand_table(
    declaration: QiecRelationDecl,
    alphabets: tuple[Symbols | None, ...],
    file_path: str,
) -> ExpandedRelation:
    """Expand a relation whose arcs are read from a file.

    Parameters
    ----------
    declaration : QiecRelationDecl
        The relation, with a ``from`` path and one table clause.
    alphabets : tuple
        The symbol names of each tape's alphabet.
    file_path : str
        The module's file, which a relative path is read against.

    Returns
    -------
    ExpandedRelation
        The arcs, marks, and weight slots, with the file's digest.

    Raises
    ------
    RelationExpansionError
        Naming the file, the row, the column, and the value that do not
        read.
    """
    clauses = [item for item in declaration.body if isinstance(item, QiecRelationTable)]
    others = [
        item for item in declaration.body if not isinstance(item, QiecRelationTable)
    ]
    if others:
        first = others[0]
        raise RelationExpansionError(
            f"relation {declaration.name!r} reads its arcs from "
            f"{declaration.source!r}, so its body has only tapes and one entries "
            "or arcs clause; declare further arcs in another relation and combine "
            "the two with union",
            getattr(first, "line", declaration.line),
            getattr(first, "col", declaration.col),
        )
    if len(clauses) != 1:
        raise RelationExpansionError(
            f"relation {declaration.name!r} reads {declaration.source!r} and needs "
            "exactly one entries or arcs clause",
            declaration.line,
            declaration.col,
        )
    if declaration.n_states is not None:
        raise RelationExpansionError(
            f"relation {declaration.name!r} reads its states from its file; remove "
            f"states={declaration.n_states}",
            declaration.line,
            declaration.col,
        )
    path = table_path(declaration, file_path)
    if path.suffix not in _DELIMITERS:
        raise RelationExpansionError(
            f"relation {declaration.name!r} reads tables with the suffixes "
            f"{', '.join(sorted(_DELIMITERS))}, not {path.name!r}",
            declaration.line,
            declaration.col,
        )
    try:
        data = path.read_bytes()
    except OSError as error:
        raise RelationExpansionError(
            f"relation {declaration.name!r} cannot read {declaration.source!r}: "
            f"{error.strerror or error}",
            declaration.line,
            declaration.col,
        ) from error
    digest = content_digest(data)
    if declaration.pin is not None:
        algorithm, pinned = _pin(declaration.pin, declaration)
        if algorithm != "blake3" or pinned != digest:
            raise RelationExpansionError(
                f"{path.name} has content hash blake3:{digest}, not the pinned "
                f"{declaration.pin[1:]}; if this change is intended, pin the new "
                f"content with @blake3:{digest}",
                declaration.line,
                declaration.col,
            )
    table = _Table(declaration, path, data)
    clause = clauses[0]
    expanded = (
        _entries(clause, table, alphabets)
        if clause.form == "entries"
        else _arcs(clause, table, alphabets)
    )
    return ExpandedRelation(
        n_states=expanded.n_states,
        state_names=expanded.state_names,
        arcs=expanded.arcs,
        initial=expanded.initial,
        final=expanded.final,
        slots=expanded.slots,
        fields=expanded.fields,
        digest=digest,
    )


__all__ = ["expand_table", "table_layout", "table_path"]
