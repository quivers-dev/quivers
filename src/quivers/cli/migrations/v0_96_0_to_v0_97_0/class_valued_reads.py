"""A class-valued name reads a tensor over its object.

The grammar is unchanged. A name whose values range over an object, a
finite domain parameter of a program, a marginalized latent or a
class-valued draw, indexes a tensor by that object, so the working
compiler gives the axis it reads the object's extent. A marginalized
chain's cell may thus take its entries over a static binder of its own,
``program cell[X : Nat, S : Nat](k, z_prev) : X * S -> S``, which the
tables it reads by ``k`` fix; at v0.96.0 that cell was refused. A data
input read by such a name takes the object's extent, where v0.96.0 read
it off the data.

Acceptance narrows, and the hop has no rewrite for it. A tensor read by a
class-valued name at an axis of another extent than the name's object is
refused where it is read, a scan cell reading a table the scanning
program passes at another extent is refused at the apply step, and a
datum of another length is refused when it is given. Each is a condition
on types: the extent of a table a scanning program passes, of a data
input, or of a latent's class axis is fixed by inference over the module
and the data, which the hop, reading one file's parse, cannot see. Where
the released file read a tensor at an extent its index could not reach,
the two readings (the table's declared extent, the index's object)
disagree, and the hop cannot tell which the author meant.

The one form the parse does show is refused at its position: a finite
domain parameter of a scan cell, over an object the file declares as a
``FinSet`` of a literal extent, subscripting a table that a program
applying a scan of the cell passes by name and declares as a value
parameter at a literal ``Fin`` of another extent at that axis, each name
bound once where it is read. The working compiler refuses the same read.
A search of the repository corpus, its fenced documentation blocks and
test sources, and the package workspaces, 198 sources that scan a cell,
found no such read. It found one cell the working compiler refuses at the
type level, a test of the compiler whose cell took its entries over a
one-element object and read tables the scanning program declared over a
static binder of its own; that test now takes the entry over a binder of
the cell.
"""

from __future__ import annotations

from collections.abc import Iterator

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    refusal,
)
from quivers.dsl.parser._registry import ParseTree
from quivers.dsl.parser.scopes import analyze_names

__all__: list[str] = []

_SUBSCRIPTS = frozenset({"let_index", "bracket_index_arg"})
"""The subscript forms: a base, then one index per axis."""


def _walk(view: SchemaView, vid: str) -> Iterator[str]:
    """Every vertex below a vertex, the vertex included, in document order.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The root.

    Yields
    ------
    str
        Each vertex of the subtree.
    """
    yield vid
    for child in view.outgoing_vids(vid):
        yield from _walk(view, child)


def _finite_objects(view: SchemaView) -> dict[str, int]:
    """The objects the file declares as ``FinSet`` of a literal extent.

    Parameters
    ----------
    view : SchemaView
        The parse.

    Returns
    -------
    dict[str, int]
        Each object's extent, by name.
    """
    objects: dict[str, int] = {}
    for declaration in view.top_level_decls():
        if view.kind(declaration) != "object_decl":
            continue
        children = view.outgoing_vids(declaration)
        constructor = [
            child for child in children if view.kind(child) == "discrete_constructor"
        ]
        if len(constructor) != 1 or not view.text(constructor[0]).startswith("FinSet"):
            continue
        sizes = [
            child
            for child in view.outgoing_vids(constructor[0])
            if view.kind(child) == "integer"
        ]
        if len(sizes) != 1:
            continue
        for child in children:
            if view.kind(child) == "identifier":
                objects[view.text(child)] = int(view.text(sizes[0]))
    return objects


def _literal_axes(view: SchemaView, type_: str) -> tuple[int | None, ...]:
    """The literal ``Fin`` extents of a declared tensor type, by axis.

    Parameters
    ----------
    view : SchemaView
        The parse.
    type_ : str
        A parameter's type.

    Returns
    -------
    tuple[int | None, ...]
        Each axis's literal extent, ``None`` for an axis of another
        extent.
    """
    if view.kind(type_) != "qiec_type_application":
        return ()
    axes: list[int | None] = []
    for argument in view.outgoing_vids(type_):
        if view.kind(argument) != "qiec_static_argument":
            continue
        literal: int | None = None
        for fin in view.outgoing_vids(argument):
            if view.kind(fin) != "qiec_fin_type":
                continue
            for index in view.outgoing_vids(fin):
                if view.kind(index) == "qiec_index_literal":
                    literal = int(view.text(index))
        axes.append(literal)
    return tuple(axes)


def _domain_factors(view: SchemaView, program: str) -> list[str]:
    """The object names of a program's domain, one per factor.

    Parameters
    ----------
    view : SchemaView
        The parse.
    program : str
        A ``program_decl``.

    Returns
    -------
    list[str]
        The factors' names, empty when a factor is not a named object.
    """
    domain = view.field(program, "domain")
    if domain is None:
        return []
    atoms = (
        view.outgoing_vids(domain)
        if view.kind(domain) == "object_product"
        else [domain]
    )
    if any(view.kind(atom) != "object_atom" for atom in atoms):
        return []
    return [view.text(atom) for atom in atoms]


def _scans(view: SchemaView) -> dict[str, str]:
    """The cell each ``define NAME = scan(CELL, ...)`` scans, by name.

    Parameters
    ----------
    view : SchemaView
        The parse.

    Returns
    -------
    dict[str, str]
        Each scan's cell.
    """
    scans: dict[str, str] = {}
    for declaration in view.top_level_decls():
        if view.kind(declaration) != "define_decl":
            continue
        name = view.field(declaration, "name")
        value = view.field(declaration, "value")
        if name is None or value is None or view.kind(value) != "scan_expr":
            continue
        inner = view.field(value, "inner")
        if inner is not None and view.kind(inner) == "expr_ident":
            scans[view.text(name)] = view.text(inner)
    return scans


def _bound(
    view: SchemaView, program: str, binders: list[tuple[int, str]]
) -> dict[str, int]:
    """How many times each name is bound inside a program.

    Parameters
    ----------
    view : SchemaView
        The parse.
    program : str
        A ``program_decl``.
    binders : list[tuple[int, str]]
        Every binder occurrence of the file, by start offset.

    Returns
    -------
    dict[str, int]
        The count of binders of each name in the program, its static
        binders included.
    """
    low, high = view.span(program)
    bound: dict[str, int] = {}
    for start, text in binders:
        if low <= start < high:
            bound[text] = bound.get(text, 0) + 1
    for binder in view.fields(program, "binders"):
        for child in view.outgoing_vids(binder):
            if view.kind(child) == "identifier":
                bound[view.text(child)] = bound.get(view.text(child), 0) + 1
    return bound


def _passed_tables(
    view: SchemaView,
    program: str,
    scans: dict[str, str],
    bound: dict[str, int],
) -> dict[str, dict[str, tuple[int | None, ...]]]:
    """The value parameters a program passes to each cell it scans.

    Parameters
    ----------
    view : SchemaView
        The parse.
    program : str
        A ``program_decl``.
    scans : dict[str, str]
        The cell of each scan.
    bound : dict[str, int]
        The binder counts of the program.

    Returns
    -------
    dict[str, dict[str, tuple[int | None, ...]]]
        By cell, each value parameter the program binds once and names in
        an ``apply`` of a scan of the cell, with its literal axes.
    """
    tables: dict[str, tuple[int | None, ...]] = {}
    for parameter in view.fields(program, "parameters"):
        if view.kind(parameter) != "qiec_value_parameter":
            continue
        parts = view.outgoing_vids(parameter)
        if len(parts) == 2 and view.kind(parts[0]) == "identifier":
            name = view.text(parts[0])
            if bound.get(name, 0) == 1:
                tables[name] = _literal_axes(view, parts[1])
    passed: dict[str, dict[str, tuple[int | None, ...]]] = {}
    for step in _walk(view, program):
        if view.kind(step) != "sample_step":
            continue
        operation = view.field(step, "operation")
        morphism = view.field(step, "morphism")
        options = view.field(step, "options")
        if (
            operation is None
            or morphism is None
            or options is None
            or view.text(operation) != "apply"
            or view.text(morphism) not in scans
        ):
            continue
        cell = passed.setdefault(scans[view.text(morphism)], {})
        for entry in view.outgoing_vids(options):
            name = view.text(entry)
            if name in tables:
                cell[name] = tables[name]
    return passed


def _class_valued_reads(view: SchemaView) -> tuple[Edit, ...]:
    """Refuse a cell's read the parse shows reaching off its index's object.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.

    Returns
    -------
    tuple[Edit, ...]
        Nothing: the feature has no rewrite.

    Raises
    ------
    MigrationError
        At the first index, a finite domain parameter of a scan cell, that
        reads an axis of a table a scanning program passes and declares at
        a literal extent other than the index's object's.
    """
    objects = _finite_objects(view)
    scans = _scans(view)
    if not objects or not scans:
        return ()
    binders = [
        (item.start, item.text)
        for item in analyze_names(ParseTree(view.schema, view.source)).occurrences
        if item.role == "binder"
    ]
    programs = {
        view.text(name): program
        for program in view.top_level_decls()
        if view.kind(program) == "program_decl"
        for name in (view.field(program, "name"),)
        if name is not None
    }
    passed: dict[str, list[dict[str, tuple[int | None, ...]]]] = {}
    for program in programs.values():
        bound = _bound(view, program, binders)
        for cell, tables in _passed_tables(view, program, scans, bound).items():
            passed.setdefault(cell, []).append(tables)
    for cell_name, uses in passed.items():
        cell = programs.get(cell_name)
        if cell is None:
            continue
        bound = _bound(view, cell, binders)
        parameters = [view.text(vid) for vid in view.fields(cell, "params")]
        factors = _domain_factors(view, cell)
        if len(parameters) != len(factors):
            continue
        entries = {
            name: (factor, objects[factor])
            for name, factor in zip(parameters, factors, strict=True)
            if factor in objects and bound.get(factor, 0) == 0
        }
        for vid in _walk(view, cell):
            if view.kind(vid) not in _SUBSCRIPTS:
                continue
            base, *indices = view.outgoing_vids(vid)
            table = view.text(base)
            if bound.get(table, 0) != 0:
                continue
            for position, index in enumerate(indices):
                name = view.text(index)
                entry = entries.get(name)
                if entry is None or bound.get(name, 0) != 1:
                    continue
                factor, extent = entry
                for tables in uses:
                    axes = tables.get(table, ())
                    declared = axes[position] if position < len(axes) else None
                    if declared is None or declared == extent:
                        continue
                    raise refusal(
                        view,
                        view.span(index)[0],
                        f"{name!r} ranges over {factor!r}, of extent {extent}, "
                        f"and reads axis {position} of {table!r}, which the "
                        f"scanning program declares at extent {declared}; an "
                        "index reads a tensor over its object, so the two "
                        "extents must agree",
                        _replacement(table, position, extent, declared),
                    )
    return ()


def _replacement(table: str, position: int, extent: int, declared: int) -> str:
    """The two readings the author chooses between.

    Parameters
    ----------
    table : str
        The tensor read.
    position : int
        The axis read.
    extent : int
        The extent of the index's object.
    declared : int
        The extent the tensor is declared at.

    Returns
    -------
    str
        The replacement text of the refusal.
    """
    return (
        f"`Fin {extent}` at axis {position} of {table!r}, or an entry over an "
        f"object of extent {declared}, such as a static binder `[N : Nat]` of "
        "the cell that the tables it reads fix"
    )


_CELL = b"""object Visit : FinSet 1
object Position : FinSet 1

program step_cell[State : Nat](k, z_prev) : Position * State -> State
    let row = logits[k, z_prev]
    marginalize z : State <- Categorical(logits=row)
        observe landing <- Normal(loc=0.0, scale=1.0)
    return z

define step_chain = scan(step_cell, init=start)

"""

FEATURE = Feature(
    name="class_valued_reads",
    file_collectors=(_class_valued_reads,),
    probes=(
        IdentityProbe(
            name="binder-entry",
            source=b"""object Visit : FinSet 1

program step_cell[Saccade : Nat, State : Nat](k, z_prev) : Saccade * State -> State
    let row = logits[k, z_prev]
    marginalize z : State <- Categorical(logits=row)
        observe landing <- Normal(loc=0.0, scale=1.0)
    return z

define step_chain = scan(step_cell, init=start)

program stepped_chain[Saccade : Nat](start : Real[Fin 2], logits : Real[Fin Saccade, Fin 2, Fin 2]) : Saccade -> Visit
    let path <- apply step_chain [logits, start]
    let total = sum(start)
    return total
""",
        ),
        IdentityProbe(
            name="agreeing-literal-entry",
            source=_CELL
            + b"""program stepped_chain(start : Real[Fin 2], logits : Real[Fin 1, Fin 2, Fin 2]) : Visit -> Visit
    let path <- apply step_chain [logits, start]
    let total = sum(start)
    return total
""",
        ),
    ),
    cuts=(
        Cut(
            name="entry-over-a-smaller-object",
            source=_CELL
            + b"""program stepped_chain(start : Real[Fin 2], logits : Real[Fin 3, Fin 2, Fin 2]) : Visit -> Visit
    let path <- apply step_chain [logits, start]
    let total = sum(start)
    return total
""",
            line=5,
            column=22,
            replacement=_replacement("logits", 0, 1, 3),
        ),
    ),
)
