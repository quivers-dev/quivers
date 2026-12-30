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

A table of tuples is returned at an object of the product of its components'
spaces, which is declared before the first program that can name it.

A class whose number is fixed only by the input data is an element of no
set the source can write. The program returns its position,
``return int(choice)``, at ``Int``; a caller that needs the class is refused
with the compiler's message.

At v0.98.0 a draw given one number took the length of its value from the
codomain, as ``Dirichlet(concentration=1.0)`` did at ``Cat``, whether or not
the program returned it. A codomain says how long a draw is only when the
draw is returned at a row of fixed length, ``Real 3`` say. Any other such
draw, and one in a program that changes its codomain, states its length,
``[over=Cat]``.

Whether a value fits its codomain is the compiler's comparison, so the hop
reads it from a check of the unit. Once every codomain is rewritten, each
file v0.98.0 accepted must be one the compiler accepts, and the hop refuses
the unit otherwise.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import (
    declaration_line,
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
from quivers.dsl.program_elaboration import CodomainElement, DeclaredTypeName
from quivers.qiec.types import render_static

__all__: list[str] = []

_RELEASE = "v0.98.0"
"""The release whose programs the hop reads."""

_COORDINATES: Mapping[str, str] = {"Real": "Values", "Complex": "ComplexValues"}
"""The number types with a coordinate space, each with the name an object of
it takes in an inserted declaration."""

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
        The factors of the program codomains and the draws given one
        number; each is rewritten at most once, and no rewritten one is
        rewritten again.
    """
    return sum(
        len(_factors(view, codomain))
        for program in _programs(view)
        if (codomain := view.field(program, "codomain")) is not None
    ) + sum(1 for step in _draws(view) if len(_numbers(view, step)) == 1)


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


def _defined_families(view: SchemaView) -> tuple[str, ...]:
    """The families a file defines as another type.

    Parameters
    ----------
    view : SchemaView
        The file's syntax tree.

    Returns
    -------
    tuple[str, ...]
        Their names, in the order the file writes them.
    """
    found = [
        (view.span(vertex.id), view.text(name))
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "family_spec"
        and view.fields(vertex.id, "definition")
        and (name := view.field(vertex.id, "name")) is not None
    ]
    return tuple(dict.fromkeys(name for _, name in sorted(found)))


def _flat_name(named: DeclaredTypeName) -> str:
    """A declared type at its arguments, over the flat program's names."""
    if not named.arguments:
        return named.name
    arguments = ", ".join(
        _flat_name(item) if isinstance(item, DeclaredTypeName) else render_static(item)
        for item in named.arguments
    )
    return f"{named.name}[{arguments}]"


def _is_codomain(text: str) -> bool:
    """Whether a program's arrow can hold a type as it is written.

    Parameters
    ----------
    text : str
        The type.

    Returns
    -------
    bool
        Whether the target's grammar reads it as a codomain; it has no
        spelling there of a function type or of a type of tables, say.
    """
    try:
        parse_validated_source(
            "HEAD", f"program p(x : Real) : A -> {text}\n    return x\n".encode()
        )
    except MigrationError:
        return False
    return True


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
        self.names = {
            name for body, _ in self.scopes for name in _declared_names(view, body)
        }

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
            return f"{node.kind} 1", _COORDINATES[node.kind], True
        if node.kind in _VALUE_NAMES:
            return node.kind, _VALUE_NAMES[node.kind], True
        if node.kind == "Fin" and node.written is not None:
            if node.written.isdigit():
                return f"FinSet {node.written}", f"Positions{node.written}", True
            return node.written, node.written, False
        for named in node.names:
            written = self.context.unit.spelled(
                self.context.path, factor.program_line, _flat_name(named)
            )
            if written is not None and _is_codomain(written):
                name = written.split("[")[0].split(".")[-1]
                return written, name, False
        defined = ", ".join(f"`{name}`" for name in _defined_families(self.view))
        listed = f" (this file defines {defined})" if defined else ""
        raise MigrationError(
            f"{self._place(factor)}: the program returns values of type "
            f"{factor.returned_type}, which the hop cannot name: the compiler reads a "
            "`family` defined as a type as that type, and reports no `record` whose "
            "name a codomain can hold; write the codomain as the type's name at its "
            f"arguments, a `record` or a `family` defined as it{listed}, or declare "
            "one"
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


def _unfixed_lengths(view: SchemaView, draws: Sequence[LocatedDraw]) -> dict[int, Edit]:
    """State the length of each draw the program does not return at a row.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    draws : Sequence[LocatedDraw]
        Every draw of the file's programs.

    Returns
    -------
    dict[int, Edit]
        The rewrite of each such draw the file writes, by the byte at which
        its step starts.

    Raises
    ------
    MigrationError
        If one step is drawn at several lengths.
    """
    holders = {
        line_column(view.source, view.span(step)[0]): program
        for step, program in _draws(view).items()
    }
    found: dict[int, Edit] = {}
    for draw in draws:
        held = holders.get((draw.line, draw.column + 1)) if draw.line else None
        if held is not None and not draw.length_fixed:
            found.update(_lengths(view, held, draw.program, draws))
    return found


def _lengths(
    view: SchemaView, program: str, name: str, draws: Sequence[LocatedDraw]
) -> dict[int, Edit]:
    """State the length of each draw that takes it from the codomain.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    program : str
        The program whose draws are read.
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


def _compared(
    view: SchemaView, codomains: Sequence[LocatedCodomain]
) -> list[tuple[str, dict[int, LocatedCodomain]]]:
    """The comparison to rewrite each program's codomain factors for.

    A program is compared at its own header, and a functor's then in each
    application at the types of the arguments; its header's comparison has the
    types its own scope writes. A program over a type parameter is compared
    only where it is instantiated, which may be a definition, a draw or
    another instance.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    codomains : Sequence[LocatedCodomain]
        Every comparison of the file's finite factors.

    Returns
    -------
    list[tuple[str, dict[int, LocatedCodomain]]]
        Each program with a factor the return does not fit, in document
        order, with such a comparison by the factor's position.

    Raises
    ------
    MigrationError
        If two instances of one program return values of different types at
        the factor, since one codomain cannot hold both.
    """
    programs = {program: view.span(program) for program in _programs(view)}
    places = {
        program: tuple(line_column(view.source, offset) for offset in span)
        for program, span in programs.items()
    }
    compared: dict[tuple[str, int], list[LocatedCodomain]] = {}
    for factor in codomains:
        written = (factor.factor_line, factor.factor_column + 1)
        header = max(
            (
                program
                for program, (start, end) in places.items()
                if start <= written < end
            ),
            key=lambda program: programs[program],
        )
        compared.setdefault((header, factor.position), []).append(factor)
    found: dict[str, dict[int, LocatedCodomain]] = {}
    for (header, position), factors in compared.items():
        line, column = places[header][0]
        own = [factor for factor in factors if factor.program_line == line]
        pending = [
            factor for factor in own or factors if not (factor.fits or factor.counted)
        ]
        if not pending:
            continue
        chosen = pending[0]
        other = next(
            (factor for factor in factors if factor.elements != chosen.elements), None
        )
        if not own and other is not None:
            raise MigrationError(
                f"line {line}, column {column}: this program returns values of type "
                f"{chosen.returned_type} where line {chosen.program_line} "
                f"instantiates it and of type {other.returned_type} where line "
                f"{other.program_line} does, and one codomain cannot hold both; "
                "write a program for each type"
            )
        found.setdefault(header, {})[position] = chosen
    return sorted(found.items(), key=lambda item: programs[item[0]])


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
        lengths they need, and the length of each draw that takes it from a
        codomain the program does not return it at.

    Raises
    ------
    MigrationError
        At a program whose returned values lie in no space the source can
        write.
    """
    checked = context.unit.checked(context.path)
    pending = _compared(
        view,
        [item for item in (*checked.codomains, *checked.instances) if item.finite],
    )
    unfixed = _unfixed_lengths(view, checked.draws)
    if not pending:
        return list(unfixed.values())
    declared: dict[str, tuple[int, str]] = {}
    edits: dict[tuple[int, int], Edit] = {
        (edit.start, edit.end): edit for edit in unfixed.values()
    }
    for program, factors in pending:
        line = declaration_line(view, program)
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
        Empty: a file that no longer checks is refused at its own path. One
        refused for what is in a file it imports is left to the check of the
        finished files (`quivers.cli.migrations._finished`).

    Raises
    ------
    FileMigrationError
        At the first such file, with the compiler's message.
    """
    released = before.at(_RELEASE)
    for item in after.files:
        checked = after.checked(item.path)
        if checked.failure is None or released.checked(item.path).failure is not None:
            continue
        if checked.failure_file is not None and Path(checked.failure_file).resolve(
            strict=False
        ) != Path(item.path).resolve(strict=False):
            continue
        raise FileMigrationError(
            item.path,
            "a finite codomain holds the elements of its set, and with the "
            "program's codomain written for the values it returns the file does "
            f"not check: {checked.failure}",
        )
    return []


_RELEASED = b"""object Row : FinSet 4

program m : Row -> Row
    observe y : Row <- Normal(loc=0.0, scale=1.0)
    return y
"""

FEATURE = Feature(
    name="finite_codomains",
    handles=("qiec-program",),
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
