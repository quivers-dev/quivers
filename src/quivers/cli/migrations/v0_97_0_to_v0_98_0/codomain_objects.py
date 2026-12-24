"""A program's coordinate or declared codomain types its return.

A program codomain factor that is a coordinate space ``Real N`` or
``Complex N``, or an object ``object P : M.T`` of a declared type, is now
the object its return value lies in. At v0.97.0 the codomain constrained
nothing: a program returned whatever its body returned, a ``Real`` table
over its plate, a ``Bool``, an ``Int``, a ``String``, a value of a declared
type, a table of tuples, and that value was its run output.

The meaning is kept by retargeting each such factor the return does not fit
to an object whose values are the returned element type, plates leading as
before. Width-one identification makes ``Real 1`` hold any real table over
plates, so a ``Real`` return gets ``Real 1`` and a ``Complex`` one
``Complex 1``; a ``Bool``, ``LogWeight``, ``Int`` or ``String`` return gets
an object of that builtin value type, and a value of a declared type ``T``
the object ``T`` itself. An element that is a product, as in a table of
tuples, gets an object whose space is the product of its components'
objects, each component retargeted by the same rule. Each object is the
first the module declares with exactly that space, in source order;
otherwise ``object <Local> : <space>`` is written before the program, with
``<Local>`` ``Values``, ``ComplexValues``, ``Flags``, ``Weights``,
``Integers``, ``Strings``, the last segment of ``T``'s written path, or for
a product its components' object names joined by ``And``, components first.
A ``<Local>`` that already names a declaration of another kind or space is
refused at the factor. A product return gets a product codomain, one
retargeted factor per component.

Whether a return fits its factor is the compiler's comparison, so the hop
reads it from the target check of the migrated file
(`quivers.cli.migrations._unit.MigrationUnit.checked`), which records each
codomain factor the compiler compared, before any refusal; a return whose
type mentions a ``Type`` binder is compared at each instance and is not
reported. Another row's rewrite of the program can change the verdict, as a
concatenation rewritten to its flat axis makes a return fit a wider
coordinate space, so the row reads the file only once no other row has an
edit left.
"""

from __future__ import annotations

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    insert_at,
    line_column,
)
from quivers.cli.migrations._unit import FileContext, LocatedCodomain
from quivers.dsl.program_elaboration import CodomainElement
from quivers.cli.migrations.v0_97_0_to_v0_98_0._axis_reads import offset_of

__all__: list[str] = []

_SPACES: dict[str, tuple[str, str]] = {
    "Real": ("Real 1", "Values"),
    "Complex": ("Complex 1", "ComplexValues"),
    "Bool": ("Bool", "Flags"),
    "LogWeight": ("LogWeight", "Weights"),
    "Int": ("Int", "Integers"),
    "String": ("String", "Strings"),
}
"""The object space and the local name that hold each builtin element kind."""


def _programs(view: SchemaView) -> list[str]:
    """The program declarations of a file, in document order."""
    return sorted(
        (
            vertex.id
            for vertex in view.schema.vertices
            if view.kind(vertex.id) == "program_decl"
        ),
        key=view.span,
    )


def _identifiers(view: SchemaView, vid: str) -> int:
    """The identifier tokens below a vertex."""
    count = 0
    stack = [vid]
    while stack:
        current = stack.pop()
        if view.kind(current) == "identifier":
            count += 1
        stack.extend(view.outgoing_vids(current))
    return count


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The names written in program codomains; each factor is retargeted
        at most once.
    """
    return sum(
        _identifiers(view, codomain)
        for program in _programs(view)
        if (codomain := view.field(program, "codomain")) is not None
    )


def _object_spaces(view: SchemaView) -> list[tuple[str, str]]:
    """Each object the file declares at top level, with its written space."""
    found: list[tuple[str, str]] = []
    for vid in view.top_level_decls():
        if view.kind(vid) != "object_decl":
            continue
        value = view.field(vid, "value")
        names = view.fields(vid, "names")
        if value is None or not names:
            continue
        space = " ".join(view.text(value).split())
        found.extend((view.text(name), space) for name in names)
    return found


def _declared_names(view: SchemaView) -> set[str]:
    """The names the file's top-level declarations bind."""
    names: set[str] = set()
    for vid in view.top_level_decls():
        for field in ("name", "names"):
            names.update(view.text(item) for item in view.fields(vid, field))
    return names


def _where(factor: LocatedCodomain) -> str:
    """The factor's position as a refusal names it."""
    return f"line {factor.factor_line}, column {factor.factor_column + 1}"


def _leaf_space(factor: LocatedCodomain, element: CodomainElement) -> tuple[str, str]:
    """The space and local name of a builtin or declared element type.

    Parameters
    ----------
    factor : LocatedCodomain
        The factor the element is returned at.
    element : CodomainElement
        A builtin's or a declared type's node.

    Returns
    -------
    tuple[str, str]
        The object space and the name of the object declared for it.

    Raises
    ------
    MigrationError
        If the compiler reports a declared type without its written path,
        or an element kind no object space of the rule holds.
    """
    if element.kind == "declared":
        if element.written is None:
            raise MigrationError(
                f"{_where(factor)}: the compiler reports a return of a declared "
                "type the file cannot name; declare the object the returned "
                "values lie in and write it as the codomain"
            )
        return element.written, element.written.split(".")[-1]
    held = _SPACES.get(element.kind)
    if held is None:
        raise MigrationError(
            f"{_where(factor)}: the compiler reports a return of element kind "
            f"{element.kind!r}, which no object space of the rule holds"
        )
    return held


class _Objects:
    """The objects a file's retargeted factors name, reused or inserted.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    """

    def __init__(self, view: SchemaView) -> None:
        self.declared = _object_spaces(view)
        self.names = _declared_names(view) | {name for name, _ in self.declared}
        self.inserted: dict[str, str] = {}
        self.pending: list[tuple[str, str]] = []

    def object_for(self, factor: LocatedCodomain, space: str, local: str) -> str:
        """The object of a space: the first declared, else one to insert.

        Parameters
        ----------
        factor : LocatedCodomain
            The factor that needs the object.
        space : str
            The object's space as written.
        local : str
            The name an inserted object takes.

        Returns
        -------
        str
            The object's name.

        Raises
        ------
        MigrationError
            If the object must be inserted and its name already names a
            declaration of the file.
        """
        reuse = next((name for name, held in self.declared if held == space), None)
        if reuse is not None:
            return reuse
        if space in self.inserted:
            return self.inserted[space]
        if local in self.names:
            raise MigrationError(
                f"{_where(factor)}: the program's return lies in {space}, and the "
                f"hop would declare `object {local} : {space}` for it, but "
                f"`{local}` already names a declaration of this module; declare an "
                "object of that space and write it as the codomain"
            )
        self.inserted[space] = local
        self.pending.append((local, space))
        return local

    def element(
        self,
        factor: LocatedCodomain,
        nodes: tuple[CodomainElement, ...],
        start: int,
    ) -> tuple[str, int]:
        """The object of the element type whose pre-order starts at a node.

        Parameters
        ----------
        factor : LocatedCodomain
            The factor the element is returned at.
        nodes : tuple[CodomainElement, ...]
            The factor's element types in pre-order.
        start : int
            The index of the element's first node.

        Returns
        -------
        tuple[str, int]
            The object's name and the index after the element's nodes.

        Raises
        ------
        MigrationError
            If the report ends inside a product, or a component or the
            object's name is refused.
        """
        if start >= len(nodes):
            raise MigrationError(
                f"{_where(factor)}: the compiler's report of the returned element "
                "type ends inside a product"
            )
        node = nodes[start]
        if node.kind != "product":
            space, local = _leaf_space(factor, node)
            return self.object_for(factor, space, local), start + 1
        parts: list[str] = []
        index = start + 1
        for _ in range(node.parts):
            name, index = self.element(factor, nodes, index)
            parts.append(name)
        return self.object_for(factor, " * ".join(parts), "And".join(parts)), index


def retargeted_codomains(view: SchemaView, context: FileContext) -> list[Edit]:
    """Retarget each codomain factor a program's return does not fit.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the migrated file.
    context : FileContext
        The file's place in the unit, through which the target compiler
        checks it.

    Returns
    -------
    list[Edit]
        The retargeted factors, and each object declaration inserted before
        the first program that needs it.

    Raises
    ------
    MigrationError
        If a local name the rewrite would declare already names another
        declaration, a returned element is of a kind no object space of the
        rule holds, or the compiler's report does not match the source.
    """
    programs = _programs(view)
    if not programs:
        return []
    checked = context.unit.checked(context.path)
    pending = [factor for factor in checked.codomains if not factor.fits]
    if not pending:
        return []
    objects = _Objects(view)
    insertions: dict[int, list[tuple[str, str]]] = {}
    edits: list[Edit] = []
    for factor in sorted(pending, key=lambda item: (item.factor_line, item.position)):
        targets: list[str] = []
        index = 0
        while index < len(factor.elements):
            name, index = objects.element(factor, factor.elements, index)
            targets.append(name)
        if objects.pending:
            program = next(
                vid
                for vid in programs
                if line_column(view.source, view.span(vid)[0])[0] == factor.program_line
            )
            insertions.setdefault(view.span(program)[0], []).extend(objects.pending)
            objects.pending.clear()
        if factor.object_name is None:
            raise MigrationError(
                f"line {factor.factor_line}, column {factor.factor_column + 1}: the "
                "program's return does not lie in the space written in its arrow; "
                "write the codomain as a declared object"
            )
        start = offset_of(view.source, factor.factor_line, factor.factor_column)
        end = start + len(factor.object_name.encode("utf-8"))
        if view.source[start:end].decode("utf-8") != factor.object_name:
            raise MigrationError(
                f"line {factor.factor_line}, column {factor.factor_column + 1}: the "
                f"compiler reports the codomain factor `{factor.object_name}` here, "
                "and the source writes something else"
            )
        edits.append(Edit(start=start, end=end, replacement=" * ".join(targets)))
    for offset, declarations in insertions.items():
        line_start = view.source.rfind(b"\n", 0, offset) + 1
        prefix = view.source[line_start:offset].decode("utf-8")
        indent = prefix[: len(prefix) - len(prefix.lstrip())]
        edits.append(
            insert_at(
                line_start,
                "".join(
                    f"{indent}object {local} : {space}\n\n"
                    for local, space in declarations
                ),
            )
        )
    return edits


FEATURE = Feature(
    name="codomain_objects",
    unit_collectors=(retargeted_codomains,),
    site_bound=site_bound,
    reads_settled=True,
    semantic=(
        "the codomain types the return at the target, and the rewrite gives each "
        "factor the return did not fit an object of the returned element type, "
        "so the core gains the declared object"
    ),
    probes=(
        IdentityProbe(
            name="real-return-at-a-coordinate-codomain",
            source=b"""object Obs : Real 1

program shift(x : Real) : Obs -> Obs
    let y = x + 1.0
    return y
""",
        ),
    ),
)
