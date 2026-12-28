"""A program's finite codomain holds the elements of the set it returns.

A finite codomain factor, ``object Row : FinSet 4`` say, holds the elements
of the set, as it does where it is a program's domain. At v0.98.0 it also
held any table over the set taken as a plate: ``program m : Row -> Row``
could return a real number per row.

The meaning is kept by writing, for each finite factor its value does not
fit, the space of the values the program returns there: ``Real 1`` and
``Complex 1`` for numbers, ``Bool``, ``Int``, ``LogWeight``, ``String`` or
``Unit`` for values of those types, ``FinSet 3`` for elements of ``Fin 3``,
and the type itself for values of a declared type. The plates of a returned
table lead, so they are not written. A codomain with another number of
factors than the program returns values is written as one factor per value.

Two spaces need a declaration, inserted before the first program that can
name it. A coordinate space gives a vector whose length only the input data
fix its own width, so numbers with such an axis are returned at
``family Measurement : Type = Real``, whose values are single numbers. A
table of tuples is returned at an object of the product of its components'
spaces.

A class whose number is fixed only by the input data is an element of no
set the source can write. The program returns its position,
``return int(choice)``, at ``Int``; a caller that needs the class is refused
with the compiler's message.

A draw may take the length of its value from the codomain, as
``Dirichlet(concentration=1.0)`` does at ``Cat``; a program that changes its
codomain states that length at the draw, ``[over=Cat]``.

Whether a value fits its codomain is the compiler's comparison, so the hop
reads it from a check of the unit. Once every codomain is rewritten, each
file v0.98.0 accepted must be one the compiler accepts, and the hop refuses
the unit otherwise.
"""

from collections.abc import Mapping, Sequence

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    insert_at,
    line_column,
    replace_span,
)
from quivers.cli.migrations._unit import (
    FileContext,
    FileMigrationError,
    LocatedCodomain,
    LocatedDraw,
    MigrationUnit,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.codomain_objects import (
    _declared_names,
    _members,
    _programs,
    _scopes,
    _shared_headers,
    _spaces_before,
    _unexported,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.codomain_sized_draws import (
    _draws,
    _numbers,
    _stated,
)
from quivers.dsl.program_elaboration import CodomainElement

__all__: list[str] = []

_RELEASE = "v0.98.0"
"""The release whose programs the hop reads."""

_COORDINATES: Mapping[str, tuple[str, str]] = {
    "Real": ("Values", "Measurement"),
    "Complex": ("ComplexValues", "ComplexMeasurement"),
}
"""The number types with a coordinate space, each with the name an object of
it and an alias of it take in an inserted declaration."""

_VALUE_NAMES: Mapping[str, str] = {
    "Bool": "Flags",
    "LogWeight": "Weights",
    "Int": "Integers",
    "String": "Strings",
    "Unit": "Units",
}
"""The builtin value types, each with the name an object of it takes in the
name of an inserted product."""


def _factors(view: SchemaView, expression: str) -> list[str]:
    """The factors a written codomain is a product of, in order.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    expression : str
        An object expression.

    Returns
    -------
    list[str]
        The expressions no product joins; parentheses only group.
    """
    kind = view.kind(expression)
    if kind == "object_paren":
        inner = view.outgoing_vids(expression)
    elif kind == "object_product":
        inner = [
            side
            for field in ("left", "right")
            if (side := view.field(expression, field)) is not None
        ]
    else:
        return [expression]
    return [factor for item in inner for factor in _factors(view, item)]


def _codomain(view: SchemaView, header: str) -> str:
    """The codomain expression of a program header.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    header : str
        A program declaration or a program a signature states.

    Returns
    -------
    str
        The expression.

    Raises
    ------
    MigrationError
        If the header writes none.
    """
    found = view.field(header, "codomain")
    if found is None:
        line, column = line_column(view.source, view.span(header)[0])
        raise MigrationError(
            f"line {line}, column {column}: the compiler compares this program's "
            "codomain, and the source writes none"
        )
    return found


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The factors of the program codomains; each is rewritten at most
        once, and no rewritten one is rewritten again.
    """
    return sum(
        len(_factors(view, codomain))
        for program in _programs(view)
        if (codomain := view.field(program, "codomain")) is not None
    )


def _after(elements: Sequence[CodomainElement], index: int) -> int:
    """The index after the nodes of one element type.

    Parameters
    ----------
    elements : Sequence[CodomainElement]
        Element types in pre-order.
    index : int
        The first node of one.

    Returns
    -------
    int
        The index after its last.
    """
    after = index + 1
    for _ in range(elements[index].parts):
        after = _after(elements, after)
    return after


class _Spaces:
    """The spaces one program's returned values are written at.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    context : FileContext
        The file's place in the unit.
    program : str
        The program.
    shared : bool
        Whether a signature of the file states the program's header, so
        that its codomain is written where only the file's names are known.
    declared : dict[str, tuple[int, str]]
        The declarations inserted for the file so far, by name: the byte
        offset each goes at, and its space.
    """

    def __init__(
        self,
        view: SchemaView,
        context: FileContext,
        program: str,
        shared: bool,
        declared: dict[str, tuple[int, str]],
    ) -> None:
        self.view = view
        self.context = context
        self.program = program
        self.shared = shared
        self.declared = declared
        self.scopes = _scopes(view, program)
        self.outer = next(
            member
            for member in view.top_level_decls()
            if view.kind(_unexported(view, member))
            in ("module_decl", "signature_decl", "program_decl")
        )
        reached = [(None, self.outer)] if shared else self.scopes
        self.objects = {
            space: name
            for body, member in reversed(reached)
            for name, space in reversed(_spaces_before(view, body, member))
        }
        self.aliases = {
            space: name
            for body, member in reversed(reached)
            for name, space in reversed(self._aliases_before(body, member))
        }
        self.names = {
            name for body, _ in self.scopes for name in _declared_names(view, body)
        }

    def _aliases_before(self, body: str | None, member: str) -> list[tuple[str, str]]:
        """The names a body gives builtin types before one of its members.

        Parameters
        ----------
        body : str | None
            A module or signature, or None for the file.
        member : str
            The member.

        Returns
        -------
        list[tuple[str, str]]
            Each ``family`` that is another name of a type, with the type
            as written.
        """
        view = self.view
        found: list[tuple[str, str]] = []
        for item in _members(view, body):
            if view.span(item)[0] >= view.span(member)[0]:
                break
            declaration = _unexported(view, item)
            definition = view.field(declaration, "definition")
            name = view.field(declaration, "name")
            if (
                view.kind(declaration) == "family_spec"
                and name is not None
                and definition is not None
                and not view.fields(declaration, "parameters")
                and not view.fields(declaration, "indices")
            ):
                found.append((view.text(name), view.text(definition)))
        return found

    def _place(self, factor: LocatedCodomain) -> str:
        """The program's place, as a refusal names it.

        Parameters
        ----------
        factor : LocatedCodomain
            A factor of the program.

        Returns
        -------
        str
            The line and column of the factor, or of the program when the
            compiler does not place the factor.
        """
        if factor.factor_line:
            return f"line {factor.factor_line}, column {factor.factor_column + 1}"
        line, column = line_column(self.view.source, self.view.span(self.program)[0])
        return f"line {line}, column {column}"

    def _declare(
        self, factor: LocatedCodomain, name: str, declaration: str, member: str
    ) -> str:
        """Insert a declaration before a member, once.

        Parameters
        ----------
        factor : LocatedCodomain
            The factor that needs it.
        name : str
            The name it declares.
        declaration : str
            Its text.
        member : str
            The declaration it goes before.

        Returns
        -------
        str
            The name.

        Raises
        ------
        MigrationError
            If the name is declared where the program could mean it.
        """
        offset = self.view.span(member)[0]
        inserted = self.declared.get(name)
        if inserted is not None and inserted[1] == declaration:
            self.declared[name] = (min(inserted[0], offset), declaration)
            return name
        if inserted is not None or name in self.names:
            raise MigrationError(
                f"{self._place(factor)}: the program returns values of type "
                f"{factor.returned_type}, and the hop would declare `{declaration}` "
                f"for them, but `{name}` already names a declaration in scope "
                "there; declare such a space under another name and write it as "
                "the codomain"
            )
        self.declared[name] = (offset, declaration)
        return name

    def leaf(self, factor: LocatedCodomain, index: int) -> tuple[str, str, bool]:
        """The space of an element that is no product.

        Parameters
        ----------
        factor : LocatedCodomain
            The factor the element is returned at.
        index : int
            The element's node.

        Returns
        -------
        tuple[str, str, bool]
            The space, the name an object of it takes, and whether every
            part of the file can name it.

        Raises
        ------
        MigrationError
            If the source can write no space of the element's type.
        """
        node = factor.elements[index]
        if node.kind in _COORDINATES:
            return f"{node.kind} 1", _COORDINATES[node.kind][0], True
        if node.kind in _VALUE_NAMES:
            return node.kind, _VALUE_NAMES[node.kind], True
        if node.kind == "Fin" and node.written is not None:
            if node.written.isdigit():
                return f"FinSet {node.written}", f"Positions{node.written}", True
            return node.written, node.written, False
        for flat in node.names:
            written = self.context.unit.spelled(
                self.context.path, factor.program_line, flat
            )
            if written is not None:
                name = written.split("[")[0].split(".")[-1]
                return written, name, False
        raise MigrationError(
            f"{self._place(factor)}: the program returns values of type "
            f"{factor.returned_type}, and the scope of the program writes no space "
            "of them; declare the object the returned values lie in and write it "
            "as the codomain"
        )

    def _product(
        self, factor: LocatedCodomain, start: int, parts: int
    ) -> tuple[str, int, bool]:
        """The object of a product type's values, declared if need be.

        Parameters
        ----------
        factor : LocatedCodomain
            The factor the product is returned at.
        start : int
            The first component's node.
        parts : int
            The number of components.

        Returns
        -------
        tuple[str, int, bool]
            The object's name, the index after the product's nodes, and
            whether every part of the file can name its space.

        Raises
        ------
        MigrationError
            If a component has no space, or the object cannot be declared
            where the codomain is written.
        """
        spaces: list[str] = []
        names: list[str] = []
        shown = True
        after = start
        for _ in range(parts):
            node = factor.elements[after]
            if node.kind == "product":
                space, after, plain = self._product(factor, after + 1, node.parts)
                name = space
            else:
                if node.data_sized:
                    raise MigrationError(
                        f"{self._place(factor)}: the program returns values of type "
                        f"{factor.returned_type}, where the number of classes of a "
                        "component is fixed only by the input data; build the "
                        "tuples with `int` of the class"
                    )
                space, name, plain = self.leaf(factor, after)
                after += 1
            spaces.append(space)
            names.append(name)
            shown = shown and plain
        space = " * ".join(spaces)
        held = self.objects.get(space)
        if held is not None:
            return held, after, shown
        if self.shared and not shown:
            raise MigrationError(
                f"{self._place(factor)}: the program returns values of type "
                f"{factor.returned_type}, and a signature states the program's "
                "header; declare an object of that type before the signature and "
                "write it as the codomain in both"
            )
        name = "And".join(names)
        member = self.outer if shown else self.scopes[0][1]
        return (
            self._declare(factor, name, f"object {name} : {space}", member),
            after,
            shown,
        )

    def target(self, factor: LocatedCodomain, single: bool) -> str:
        """What the codomain writes for the value a factor receives.

        Parameters
        ----------
        factor : LocatedCodomain
            The factor.
        single : bool
            Whether the value is one of several the codomain has a factor
            for, so that a tuple needs one object and not one factor per
            component.

        Returns
        -------
        str
            The space, or the product of the components' spaces.

        Raises
        ------
        MigrationError
            If a component has no space the program can name.
        """
        components = 0
        index = 0
        while index < len(factor.elements):
            index = _after(factor.elements, index)
            components += 1
        if single and components > 1:
            return self._product(factor, 0, components)[0]
        found: list[str] = []
        index = 0
        while index < len(factor.elements):
            node = factor.elements[index]
            if node.kind == "product":
                name, index, _ = self._product(factor, index + 1, node.parts)
                found.append(name)
                continue
            if node.data_sized:
                found.append("Int")
            elif node.kind in _COORDINATES and factor.open_extent:
                alias = self.aliases.get(node.kind)
                if alias is None:
                    name = _COORDINATES[node.kind][1]
                    alias = self._declare(
                        factor, name, f"family {name} : Type = {node.kind}", self.outer
                    )
                found.append(alias)
            else:
                found.append(self.leaf(factor, index)[0])
            index += 1
        return " * ".join(found)


def _positions(
    view: SchemaView, program: str, factors: Sequence[LocatedCodomain], count: int
) -> list[Edit]:
    """Return the position of each class whose number only the data fix.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    program : str
        The program.
    factors : Sequence[LocatedCodomain]
        The factors rewritten.
    count : int
        The number of factors the codomain writes.

    Returns
    -------
    list[Edit]
        ``int(...)`` around each such returned value.

    Raises
    ------
    MigrationError
        If the class is a component of a value the program does not write
        as a tuple.
    """
    if not any(item.data_sized for factor in factors for item in factor.elements):
        return []
    start, end = view.span(program)
    (step,) = (
        vertex.id
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "return_step"
        and start <= view.span(vertex.id)[0] < end
    )
    value = view.field(step, "return")
    assert value is not None
    written = (
        view.fields(value, "items") if view.kind(value) == "let_tuple" else [value]
    )
    edits: dict[int, Edit] = {}
    # A codomain of one factor, or of another number than the values, has
    # its value's components in the order the program writes them.
    apart = count > 1 and not factors[0].unpaired
    for factor in factors:
        for index, element in enumerate(factor.elements):
            if not element.data_sized:
                continue
            position = factor.position if apart else index
            if view.kind(value) == "return_labeled_tuple" or len(written) != (
                count if apart else len(factor.elements)
            ):
                line, column = line_column(view.source, view.span(step)[0])
                raise MigrationError(
                    f"line {line}, column {column}: the number of classes of a "
                    "returned component is fixed only by the input data; return "
                    "`int` of the class in a written tuple"
                )
            edits[position] = replace_span(
                view, written[position], f"int({view.text(written[position])})"
            )
    return list(edits.values())


def _lengths(
    view: SchemaView, program: str, name: str, draws: Sequence[LocatedDraw]
) -> dict[int, Edit]:
    """State the length of each draw that takes it from a rewritten codomain.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    program : str
        The program whose codomain is rewritten.
    name : str
        Its name in the flat program.
    draws : Sequence[LocatedDraw]
        Every draw of the file's programs.

    Returns
    -------
    dict[int, Edit]
        The rewrite of each such draw, by the byte at which its step starts.

    Raises
    ------
    MigrationError
        If the draw is in a program drawn in place that other programs draw
        at another length, or the source writes no such step.
    """
    holders = _draws(view)
    placed = {
        line_column(view.source, view.span(step)[0]): step
        for step in holders
        if len(_numbers(view, step)) == 1
    }
    found: dict[int, Edit] = {}
    for draw in draws:
        length = draw.codomain_length
        if draw.program != name or length is None:
            continue
        step = placed.get((draw.line, draw.column + 1))
        if step is None:
            line, column = line_column(view.source, view.span(program)[0])
            raise MigrationError(
                f"line {line}, column {column}: the draw {draw.site!r} takes its "
                "length from this program's codomain, and its step is in another "
                "file or has no single number to repeat; write its axis there, as "
                "`[over=...]`"
            )
        lengths = {
            item.codomain_length
            for item in draws
            if (item.line, item.column) == (draw.line, draw.column)
        }
        if len(lengths) > 1:
            raise MigrationError(
                f"line {draw.line}, column {draw.column + 1}: this draw takes its "
                "length from the codomain of each program that runs it, and they "
                "give it different lengths; write its axis, as `[over=...]`, in a "
                "program for each length"
            )
        start = view.span(step)[0]
        if holders[step] == program:
            found[start] = _stated(view, step, program, length)
        else:
            (number,) = _numbers(view, step)
            entries = ", ".join([view.text(number)] * length)
            found[start] = replace_span(view, number, f"[{entries}]")
    return found


def finite_codomains(view: SchemaView, context: FileContext) -> list[Edit]:
    """Write the space of the values each finite codomain factor receives.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The file's place in the unit, through which the compiler checks it.

    Returns
    -------
    list[Edit]
        The rewritten codomains, with the declarations, positions and
        lengths they need.

    Raises
    ------
    MigrationError
        At a program whose returned values lie in no space the source can
        write.
    """
    checked = context.unit.checked(context.path)
    pending = [
        factor
        for factor in checked.codomains
        if factor.finite and not factor.fits and not factor.counted
    ]
    if not pending:
        return []
    headers = {
        line_column(view.source, view.span(program)[0])[0]: program
        for program in _programs(view)
    }
    declared: dict[str, tuple[int, str]] = {}
    edits: dict[tuple[int, int], Edit] = {}
    for line in sorted({factor.program_line for factor in pending}):
        program = headers[line]
        # A functor's program is compared at its parameters' signatures, and
        # then in each application at the types of the arguments. The first
        # comparison has the types its own scope writes.
        factors: dict[int, LocatedCodomain] = {}
        for factor in pending:
            if factor.program_line == line:
                factors.setdefault(factor.position, factor)
        first = factors[min(factors)]
        reported = tuple(factors.values())
        others = _shared_headers(view, program)
        stated = view.kind(program) == "program_spec" or bool(others)
        spaces = _Spaces(view, context, program, stated, declared)
        written = [_factors(view, _codomain(view, item)) for item in (program, *others)]
        if first.unpaired:
            reported = (first,)
            text = spaces.target(first, single=False)
            for header in (program, *others):
                codomain = _codomain(view, header)
                edits[view.span(codomain)] = replace_span(view, codomain, text)
        else:
            for position, factor in factors.items():
                text = spaces.target(factor, single=len(written[0]) > 1)
                for row in written:
                    if position >= len(row):
                        raise MigrationError(
                            f"line {line}: the compiler compares factor "
                            f"{position + 1} of the program's codomain, and the "
                            f"source writes {len(row)}"
                        )
                    edits[view.span(row[position])] = replace_span(
                        view, row[position], text
                    )
        for edit in (
            *_positions(view, program, reported, len(written[0])),
            *_lengths(view, program, first.program, checked.draws).values(),
        ):
            edits[edit.start, edit.end] = edit
    inserted: dict[int, list[str]] = {}
    for offset, declaration in declared.values():
        inserted.setdefault(offset, []).append(declaration)
    for offset, declarations in inserted.items():
        start = view.source.rfind(b"\n", 0, offset) + 1
        prefix = view.source[start:offset].decode("utf-8")
        indent = prefix[: len(prefix) - len(prefix.lstrip())]
        edits[start, start] = insert_at(
            start, "".join(f"{indent}{item}\n\n" for item in declarations)
        )
    return list(edits.values())


def _still_checked(before: MigrationUnit, after: MigrationUnit) -> list[str]:
    """Refuse a unit with a file the release accepts and the compiler does not.

    Parameters
    ----------
    before : MigrationUnit
        The unit before the hop's unit rewrites.
    after : MigrationUnit
        The finished unit.

    Returns
    -------
    list[str]
        Empty: a file that no longer checks is refused at its own path.

    Raises
    ------
    FileMigrationError
        At the first such file, with the compiler's message.
    """
    released = before.at(_RELEASE)
    for item in after.files:
        failure = after.checked(item.path).failure
        if failure is None or released.checked(item.path).failure is not None:
            continue
        raise FileMigrationError(
            item.path,
            "a finite codomain holds the elements of its set, and with the "
            "program's codomain written for the values it returns the file does "
            f"not check: {failure}",
        )
    return []


_RELEASED = b"""object Row : FinSet 4

program m : Row -> Row
    observe y : Row <- Normal(loc=0.0, scale=1.0)
    return y
"""

FEATURE = Feature(
    name="finite_codomains",
    unit_collectors=(finite_codomains,),
    site_bound=site_bound,
    verifiers=(_still_checked,),
    reads_settled=True,
    emits=("int",),
    semantic=(
        "a program's codomain is part of its checked core, and the rewrite "
        "changes it to the space of the returned values"
    ),
    probes=(
        IdentityProbe(
            name="element-return-at-a-finite-codomain",
            source=b"""object Row : FinSet 4

program echo(x) : Row -> Row
    return x
""",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="real-table-at-its-plate",
            source=_RELEASED,
            expected=_RELEASED.replace(b"-> Row", b"-> Real 1"),
        ),
    ),
)
