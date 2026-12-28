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
the codomain ``T`` itself, which names the object of its values. An element that is a product, as in a table of
tuples, gets an object whose space is the product of its components'
objects, each component retargeted by the same rule. Each object is the
first one with exactly that space which the program can name: declared
before it, in its own module body or an enclosing one. Otherwise
``object <Local> : <space>`` is written, with ``<Local>`` ``Values``,
``ComplexValues``, ``Flags``, ``Weights``, ``Integers``, ``Strings``, or
for a product its components' object names joined by ``And``, components
first, a declared type's object there taking the last segment of its path. An object of builtin
values goes before the first program, module or signature of the file, so
that every one of them can name it; one that holds a declared type goes
before the program, where the type is known to be in scope. A ``<Local>``
that already names a declaration in one of those scopes is refused at the
factor. A product return gets a product codomain, one retargeted factor per
component.

A signature of the file may state the program's header. The codomain it
states, and that of every module which implements it, is retargeted along
with the program's, since the headers must agree.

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
    """The program headers of a file, declared or stated, in document order.

    A signature's program is checked too, where a functor draws from it.
    """
    return sorted(
        (
            vertex.id
            for vertex in view.schema.vertices
            if view.kind(vertex.id) in ("program_decl", "program_spec")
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


_BODIES = frozenset({"module_decl", "signature_decl"})
_DECLARES_PROGRAMS = _BODIES | {"program_decl"}


def _unexported(view: SchemaView, vid: str) -> str:
    """The declaration an ``export`` wraps, or the vertex itself."""
    if view.kind(vid) != "exported_decl":
        return vid
    inner = view.outgoing_vids(vid)
    return inner[0] if inner else vid


def _members(view: SchemaView, body: str | None) -> list[str]:
    """The declarations of a module or signature body, or of the file."""
    if body is None:
        return view.top_level_decls()
    own = {view.field(body, "name"), view.field(body, "signature")}
    return sorted(
        (item for item in view.outgoing_vids(body) if item not in own),
        key=view.span,
    )


def _scopes(view: SchemaView, vid: str) -> list[tuple[str | None, str]]:
    """The bodies around a declaration, innermost first, the file last.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    vid : str
        A declaration.

    Returns
    -------
    list[tuple[str | None, str]]
        Each body (None for the file) with the member of it that holds the
        declaration.
    """
    start, end = view.span(vid)
    found: list[tuple[str | None, str]] = []
    body: str | None = None
    while True:
        member = next(
            (
                item
                for item in _members(view, body)
                if view.span(item)[0] <= start and end <= view.span(item)[1]
            ),
            None,
        )
        if member is None:
            break
        found.append((body, member))
        inner = _unexported(view, member)
        if inner == vid or view.kind(inner) not in _BODIES:
            break
        body = inner
    return found[::-1]


def _spaces_before(
    view: SchemaView, body: str | None, member: str
) -> list[tuple[str, str]]:
    """Each object a body declares before a member, with its written space."""
    found: list[tuple[str, str]] = []
    for item in _members(view, body):
        if view.span(item)[0] >= view.span(member)[0]:
            break
        declaration = _unexported(view, item)
        if view.kind(declaration) == "family_spec":
            definition = view.field(declaration, "definition")
            name = view.field(declaration, "name")
            if (
                name
                and definition
                and view.text(definition) in ("Real", "Complex")
                and not view.field(declaration, "parameters")
                and not view.field(declaration, "indices")
            ):
                found.append((view.text(name), view.text(definition)))
            continue
        value = view.field(declaration, "value")
        if view.kind(declaration) != "object_decl" or value is None:
            continue
        space = " ".join(view.text(value).split())
        found.extend(
            (view.text(name), space) for name in view.fields(declaration, "names")
        )
    return found


def _declared_names(view: SchemaView, body: str | None) -> set[str]:
    """The names a body's declarations bind."""
    names: set[str] = set()
    for item in _members(view, body):
        declaration = _unexported(view, item)
        for field in ("name", "names"):
            names.update(view.text(name) for name in view.fields(declaration, field))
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
    if factor.finite and element.kind in ("Real", "Complex"):
        return element.kind, (
            "Measurement" if element.kind == "Real" else "ComplexMeasurement"
        )
    if factor.finite and element.data_sized:
        # The 0.99 collector reads the position at the return. No finite
        # object can name the number of categories in a host datum.
        return _SPACES["Int"]
    if factor.finite and element.kind == "Fin" and element.written is not None:
        # The returned class can have a fixed size even where the old
        # codomain names the size of the observation plate.
        return f"FinSet {element.written}", f"Positions{element.written}"
    held = _SPACES.get(element.kind)
    if held is None:
        raise MigrationError(
            f"{_where(factor)}: the compiler reports a return of element kind "
            f"{element.kind!r}, which no object space of the rule holds"
        )
    return held


def _declaration(local: str, space: str) -> str:
    """A scalar alias preserves data-sized axes that a width of one would fix."""
    if space in ("Real", "Complex"):
        return f"family {local} : Type = {space}"
    return f"object {local} : {space}"


class _Objects:
    """The objects a program's retargeted factors name, reused or inserted.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    program : str
        The program declaration whose factors are retargeted.
    shared : bool
        Whether a signature of the file states the program's header, so
        that the objects must be ones the signature can name too.
    """

    def __init__(self, view: SchemaView, program: str, shared: bool) -> None:
        self.scopes = _scopes(view, program)
        self.shared = shared
        self.outer = next(
            member
            for member in view.top_level_decls()
            if view.kind(_unexported(view, member)) in _DECLARES_PROGRAMS
        )
        usable = [(None, self.outer)] if shared else self.scopes
        self.declared = [
            pair
            for body, member in usable
            for pair in _spaces_before(view, body, member)
        ]
        self.names = {
            name for body, _ in self.scopes for name in _declared_names(view, body)
        }
        self.pending: list[tuple[str, str, str]] = []

    def object_for(
        self, factor: LocatedCodomain, space: str, local: str, builtin: bool
    ) -> str:
        """The object of a space: the first in scope, else one to insert.

        Parameters
        ----------
        factor : LocatedCodomain
            The factor that needs the object.
        space : str
            The object's space as written.
        local : str
            The name an inserted object takes.
        builtin : bool
            Whether the space names builtin values only.

        Returns
        -------
        str
            The object's name.

        Raises
        ------
        MigrationError
            If the object must be inserted and its name already names a
            declaration in scope, or it is of a declared type and a
            signature states the program's header.
        """
        matches = {space}
        if factor.finite and not factor.open_extent and space in ("Real", "Complex"):
            matches.add(f"{space} 1")
        reuse = next((name for name, held in self.declared if held in matches), None)
        if reuse is not None:
            return reuse
        if self.shared and not builtin:
            raise MigrationError(
                f"{_where(factor)}: the program's return lies in {space}, and a "
                "signature states the program's header; declare an object of that "
                "space before the signature and write it as the codomain in both"
            )
        if local in self.names:
            raise MigrationError(
                f"{_where(factor)}: the program's return lies in {space}, and the "
                f"hop would declare `{_declaration(local, space)}` for it, but "
                f"`{local}` already names a declaration in scope there; declare an "
                "object of that space and write it as the codomain"
            )
        self.names.add(local)
        self.declared.append((local, space))
        anchor = self.outer if builtin else self.scopes[0][1]
        self.pending.append((anchor, local, space))
        return local

    def target(self, factor: LocatedCodomain, start: int) -> tuple[str, int]:
        """What the codomain writes for one component of the return.

        A type names the object of its values, so a component of a declared
        type is written as the type unless an object of it is in scope.

        Parameters
        ----------
        factor : LocatedCodomain
            The factor the component is returned at.
        start : int
            The index of the component's first node.

        Returns
        -------
        tuple[str, int]
            The object or type, and the index after the component's nodes.

        Raises
        ------
        MigrationError
            If the component's object is refused.
        """
        node = factor.elements[start]
        if node.kind != "declared" or self.shared:
            name, index, _ = self.element(factor, factor.elements, start)
            return name, index
        space, _ = _leaf_space(factor, node)
        held = next((name for name, item in self.declared if item == space), None)
        return held or space, start + 1

    def element(
        self,
        factor: LocatedCodomain,
        nodes: tuple[CodomainElement, ...],
        start: int,
    ) -> tuple[str, int, bool]:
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
        tuple[str, int, bool]
            The object's name, the index after the element's nodes, and
            whether the element is made of builtin values only.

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
            builtin = node.kind != "declared"
            name = self.object_for(factor, space, local, builtin)
            return name, start + 1, builtin
        parts: list[str] = []
        builtin = True
        index = start + 1
        for _ in range(node.parts):
            name, index, plain = self.element(factor, nodes, index)
            parts.append(name)
            builtin = builtin and plain
        joined = self.object_for(factor, " * ".join(parts), "And".join(parts), builtin)
        return joined, index, builtin


def _stated_signatures(view: SchemaView, program: str) -> list[str]:
    """The signatures a program's module is matched against, as written.

    A program a signature states belongs to that signature. A module is matched against the signature it is ascribed and against
    that of each functor parameter it is the argument of.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    program : str
        A program declaration, or a program a signature states.

    Returns
    -------
    list[str]
        The signature names, empty for a program of the file itself.
    """
    body = _scopes(view, program)[0][0]
    if body is None:
        return []
    name = view.field(body, "name")
    module = None if name is None else view.text(name)
    if view.kind(body) == "signature_decl":
        return [] if module is None else [module]
    ascribed = [
        view.text(item).split()[0]
        for item in view.outgoing_vids(body)
        if view.kind(item) == "signature_expr"
    ]
    functors: dict[str, list[str]] = {}
    applications: list[str] = []
    for vertex in view.schema.vertices:
        kind = view.kind(vertex.id)
        if kind == "module_decl" and (own := view.field(vertex.id, "name")) is not None:
            functors[view.text(own)] = [
                view.text(expression).split()[0]
                for item in view.outgoing_vids(vertex.id)
                if view.kind(item) == "module_parameter"
                and (expression := view.field(item, "signature")) is not None
            ]
        elif kind == "module_application":
            applications.append(vertex.id)
    for vid in applications:
        functor = view.field(vid, "functor")
        if functor is None:
            continue
        taken = functors.get(view.text(functor), [])
        arguments = view.fields(vid, "arguments")
        ascribed.extend(
            signature
            for signature, argument in zip(taken, arguments, strict=False)
            if view.text(argument) == module
        )
    return list(dict.fromkeys(ascribed))


def _factor_tokens(view: SchemaView, header: str) -> list[str]:
    """The object names a program's written codomain is a product of."""
    codomain = view.field(header, "codomain")
    if codomain is None:
        return []
    names: list[str] = []
    stack = [codomain]
    while stack:
        current = stack.pop()
        if view.kind(current) == "identifier":
            names.append(current)
        stack.extend(view.outgoing_vids(current))
    return sorted(names, key=view.span)


def _header_name(view: SchemaView, header: str) -> str | None:
    """The name of a program declaration or of the program a signature states."""
    name = view.field(header, "name")
    return None if name is None else view.text(name)


def _shared_headers(view: SchemaView, program: str) -> list[str]:
    """The other headers of the file that must agree with a program's.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    program : str
        A program declaration.

    Returns
    -------
    list[str]
        The headers of the program's name in the signatures its module is
        matched against (`_stated_signatures`) and in the other modules
        matched against them. Empty when no signature of the file states
        the program.
    """
    signatures = set(_stated_signatures(view, program))
    name = _header_name(view, program)
    matched = [
        header
        for header in _programs(view)
        if _header_name(view, header) == name
        and signatures & set(_stated_signatures(view, header))
    ]
    if all(view.kind(header) == "program_decl" for header in matched):
        return []
    return [header for header in matched if header != program]


def retargeted_codomains(
    view: SchemaView, context: FileContext, *, finite: bool = False
) -> list[Edit]:
    """Retarget each codomain factor a program's return does not fit.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the migrated file.
    context : FileContext
        The file's place in the unit, through which the target compiler
        checks it.
    finite : bool
        Select the newly checked finite factors for the next hop.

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
    # A class returned at a finite set of another size is read as its position.
    pending = [
        factor
        for factor in checked.codomains
        if factor.finite == finite and not factor.fits and not factor.counted
    ]
    if not pending:
        return []
    insertions: dict[int, list[tuple[str, str]]] = {}
    edits: dict[tuple[int, int], Edit] = {}
    # A report changes what the next program can name, so one program is
    # retargeted at a time; the row runs again on the result.
    first = min(factor.program_line for factor in pending)
    program = next(
        vid
        for vid in programs
        if line_column(view.source, view.span(vid)[0])[0] == first
    )
    headers = _shared_headers(view, program)
    stated = view.kind(program) == "program_spec" or bool(headers)
    objects = _Objects(view, program, shared=stated)
    factors = sorted(
        (factor for factor in pending if factor.program_line == first),
        key=lambda item: item.position,
    )
    # On an arity error the compiler reports the same whole return at
    # every factor. Give that return one product, once, even when its
    # arity is smaller than the released codomain's.
    reshape = (
        finite
        and len(factors) > 1
        and {item.position for item in factors}
        == set(range(len(_factor_tokens(view, program))))
        and all(
            (item.returned, item.elements) == (factors[0].returned, factors[0].elements)
            for item in factors
        )
    )
    for factor in factors[:1] if reshape else factors:
        targets: list[str] = []
        index = 0
        while index < len(factor.elements):
            name, index = objects.target(factor, index)
            targets.append(name)
        if factor.object_name is None:
            raise MigrationError(
                f"line {factor.factor_line}, column {factor.factor_column + 1}: the "
                "program's return does not lie in the space written in its arrow; "
                "write the codomain as a declared object"
            )
        # The compiler reports the object's resolved name (``inner:Out``), and
        # the source may write a path or an opened name for it, so the place
        # of the report decides which factor it is.
        start = offset_of(view.source, factor.factor_line, factor.factor_column)
        written = next(
            (
                token
                for token in _factor_tokens(view, program)
                if view.span(token)[0] == start
            ),
            None,
        )
        if written is None:
            raise MigrationError(
                f"line {factor.factor_line}, column {factor.factor_column + 1}: the "
                f"compiler reports the codomain factor `{factor.object_name}` here, "
                "and the source writes no factor"
            )
        spans = []
        for header in (program, *headers):
            if reshape:
                codomain = view.field(header, "codomain")
                if codomain is not None:
                    spans.append(view.span(codomain))
                continue
            if header == program:
                spans.append(view.span(written))
                continue
            tokens = _factor_tokens(view, header)
            if factor.position < len(tokens):
                token = tokens[factor.position]
                if view.text(token) == view.text(written):
                    spans.append(view.span(token))
        for span in spans:
            edits[span] = Edit(
                start=span[0], end=span[1], replacement=" * ".join(targets)
            )
    for anchor, local, space in objects.pending:
        insertions.setdefault(view.span(anchor)[0], []).append((local, space))
    for offset, declarations in insertions.items():
        line_start = view.source.rfind(b"\n", 0, offset) + 1
        prefix = view.source[line_start:offset].decode("utf-8")
        indent = prefix[: len(prefix) - len(prefix.lstrip())]
        edits[line_start, line_start] = insert_at(
            line_start,
            "".join(
                f"{indent}{_declaration(local, space)}\n\n"
                for local, space in declarations
            ),
        )
    return list(edits.values())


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
