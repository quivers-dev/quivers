"""A program's codomain types its return.

A program codomain factor is now the object its return value lies in: a
finite set ``FinSet K`` holds class codes (``Int`` over leading plates), a
coordinate space ``Real N`` or ``Complex N`` holds numbers, and an object
``object P : M.T`` holds the values of a declared type. At v0.97.0 the
codomain constrained nothing: a program returned whatever its body
returned, a ``Real`` table over its plate, a ``Bool``, a ``LogWeight``, a
value of a declared type, and that value was its run output.

The meaning is kept by retargeting each factor the return does not fit to
an object whose values are the returned element type, plates leading as
before. Width-one identification makes ``Real 1`` hold any real table over
plates, so a ``Real`` return gets ``Real 1``, a ``Complex`` one
``Complex 1``, a ``Bool`` one ``Bool``, a ``LogWeight`` one ``LogWeight``,
and a value of a declared type ``T`` the object ``T`` itself. An ``Int``
return fits a finite set and is left alone. The factor is retargeted to the
first object the module declares with exactly that space, in source order;
otherwise ``object <Local> : <space>`` is written before the program, with
``<Local>`` ``Values``, ``ComplexValues``, ``Flags``, ``Weights``, or the
last segment of ``T``'s written path. A ``<Local>`` that already names a
declaration of another kind or space is refused at the factor. A product
return gets a product codomain, one retargeted factor per component.

Whether a return fits its factor is the compiler's comparison, so the hop
reads it from the target check of the migrated file
(`quivers.cli.migrations._unit.MigrationUnit.checked`), which records each
codomain factor the compiler compared, before any refusal; a return whose
type mentions a ``Type`` binder is compared at each instance and is not
reported.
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
from quivers.cli.migrations.v0_97_0_to_v0_98_0._axis_reads import offset_of

__all__: list[str] = []

_SPACES: dict[str, tuple[str, str]] = {
    "Real": ("Real 1", "Values"),
    "Complex": ("Complex 1", "ComplexValues"),
    "Bool": ("Bool", "Flags"),
    "LogWeight": ("LogWeight", "Weights"),
}
"""The object space and the local name that hold each element kind."""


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


def _space(factor: LocatedCodomain, element: str) -> tuple[str, str] | None:
    """The space and local name one returned component is retargeted to.

    Parameters
    ----------
    factor : LocatedCodomain
        The factor the component is returned at.
    element : str
        The component's element kind.

    Returns
    -------
    tuple[str, str] or None
        The object space and the name of the object declared for it, or
        None for an ``Int`` component, which fits.

    Raises
    ------
    MigrationError
        If the compiler reports an element kind the rule does not know, or
        a declared type without its written path.
    """
    if element == "Int":
        return None
    if element == "declared":
        if factor.returned_written is None:
            raise MigrationError(
                f"line {factor.factor_line}, column {factor.factor_column + 1}: the "
                "compiler reports a return of a declared type without its written "
                "path"
            )
        return factor.returned_written, factor.returned_written.split(".")[-1]
    held = _SPACES.get(element)
    if held is None:
        raise MigrationError(
            f"line {factor.factor_line}, column {factor.factor_column + 1}: the "
            f"compiler reports a return of element kind {element!r}, which no "
            "object space of the rule holds"
        )
    return held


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
        declaration, or the compiler's report does not match the source.
    """
    programs = _programs(view)
    if not programs:
        return []
    checked = context.unit.checked(context.path)
    pending = [
        factor
        for factor in checked.codomains
        if not factor.fits and (factor.finite or factor.coordinate)
    ]
    if not pending:
        return []
    declared = _object_spaces(view)
    names = _declared_names(view)
    inserted: dict[str, str] = {}
    insertions: dict[int, list[tuple[str, str]]] = {}
    edits: list[Edit] = []
    for factor in sorted(pending, key=lambda item: (item.factor_line, item.position)):
        components = [_space(factor, element) for element in factor.elements]
        if all(component is None for component in components):
            continue
        targets: list[str] = []
        for component in components:
            if component is None:
                raise MigrationError(
                    f"line {factor.factor_line}, column {factor.factor_column + 1}: a "
                    "product return mixes an Int component, which fits a finite "
                    "set, with components that do not; write the codomain as a "
                    "product of the objects each component lies in"
                )
            space, local = component
            reuse = next((name for name, held in declared if held == space), None)
            if reuse is not None:
                targets.append(reuse)
                continue
            if local in names or local in {name for name, _ in declared}:
                raise MigrationError(
                    f"line {factor.factor_line}, column {factor.factor_column + 1}: the "
                    f"program's return lies in {space}, and the hop would declare "
                    f"`object {local} : {space}` for it, but `{local}` already names "
                    "a declaration of this module; declare an object of that space "
                    "and write it as the codomain"
                )
            if space not in inserted:
                inserted[space] = local
                program = next(
                    vid
                    for vid in programs
                    if line_column(view.source, view.span(vid)[0])[0]
                    == factor.program_line
                )
                insertions.setdefault(view.span(program)[0], []).append((local, space))
            targets.append(inserted[space])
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
    semantic=(
        "the codomain types the return at the target, and the rewrite gives each "
        "factor the return did not fit an object of the returned element type, "
        "so the core gains the declared object"
    ),
    probes=(
        IdentityProbe(
            name="int-return-at-a-finite-codomain",
            source=b"""object Row : FinSet 3

program pick(i : Int) : Row -> Row
    return i
""",
        ),
    ),
)
