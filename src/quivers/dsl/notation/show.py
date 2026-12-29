"""Printing through notation inside the language: generated ``Show`` instances.

When a program opens notations, each sort of a signature they cover gets
its ``Show`` instance, ``Sig.S.show``, generated from those notations
instead of from the signature alone. The instance is ordinary QIEC code:
one computation per production tries the production's template against a
term (case analysis on its constructors, the generated ``occurs`` and
``subst`` operations to strengthen a subterm past a binder the template
introduces, and ``eq`` for a hole the template uses twice). The printer of
a sort is one computation per production, most specific first, each of which
calls the next when its production does not fit, and the last writes the
constructor application ``Op(...)``. Parentheses follow the precedence DAG
exactly as the host printer's do: an operand is printed in a position, a
constructor of a generated family, and a production is wrapped by a case on
the position. The nesting of the generated source does not depend on the
number of productions. A bound variable is named
``x`` followed by the number of variables of every sort bound around it, so
names are fresh by construction, and each printer takes the names in scope,
one list per variable sort, innermost first, since a variable counts the
binders of its own sort. A free variable is written ``#k``, after its sort
when the signature binds several. Derived instances and every diagnostic that renders a value
through its family's ``show`` then display the user's notation.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import didactic.api as dx

from quivers.dsl.ast_nodes import Statement
from quivers.dsl.notation.syntax_values import SyntaxValue
from quivers.dsl.notation.table import (
    NotationTable,
    Production,
    SyntaxInfo,
    TemplateAbstraction,
    TemplateApply,
    TemplateHole,
    TemplateLeaf,
    TemplateNode,
    TemplateVariable,
    piece_edges,
    written_member,
)
from quivers.dsl.notation.hygiene import variable_sorts
from quivers.dsl.parser.core import parse
from quivers.qiec.names import member_name
from quivers.structural.families import family_name, variable_name

_PAD = "    "

_QUOTE_TEXT = "__notation_quote__"
"""A string the generated source spells for a quotation mark, which QVR
string literals cannot contain; it is replaced after parsing."""

_NAMES, _NIL, _CONS = "__NotationNames", "__NotationNil", "__NotationCons"
"""The generated family of lists of names in scope and its constructors."""

_POSITION, _ANYWHERE = "__NotationPosition", "__NotationAnywhere"
"""The generated family of positions an operand is printed in, and the
position where no production needs parentheses."""

_QUOTE = f'"{_QUOTE_TEXT}"'


def _text(value: str) -> str:
    """A QVR string literal.

    Parameters
    ----------
    value : str
        The text.

    Returns
    -------
    str
        The literal.
    """
    return json.dumps(value, ensure_ascii=False)


class _Names:
    """Placeholders for flat names, which QVR source cannot spell."""

    def __init__(self) -> None:
        self.flat: dict[str, str] = {}
        self.placeholders: dict[str, str] = {}

    def __call__(self, name: str) -> str:
        found = self.placeholders.get(name)
        if found is None:
            found = f"__notation_name_{len(self.placeholders)}"
            self.placeholders[name] = found
            self.flat[found] = name
        return found


class _Generator:
    """Generate the printers of one notation table."""

    def __init__(self, table: NotationTable) -> None:
        self.table = table
        self.names = _Names()
        self.sorts: dict[tuple[str, str], int] = {}
        for info in table.syntaxes:
            for sort in info.signature.sorts_t:
                if sort.kind == "object" and info.key(sort.name)[0] == info.name:
                    self.sorts[(info.name, sort.name)] = len(self.sorts)
        self.productions = list(table.productions)
        self.fresh = 0
        # Two edges that admit the same productions are one position.
        rows = {
            (index, side): tuple(
                self.allowed(parent, side, child) for child in self.productions
            )
            for index, parent in enumerate(self.productions)
            for side in ("lead", "trail")
        }
        free = tuple(True for _ in self.productions)
        self.admitted: dict[str, tuple[bool, ...]] = {_ANYWHERE: free}
        names = {free: _ANYWHERE}
        self.positions: dict[tuple[int, str], str] = {}
        for edge, row in rows.items():
            if row not in names:
                names[row] = f"__NotationEdge_{len(names)}"
                self.admitted[names[row]] = row
            self.positions[edge] = names[row]

    # -- naming ----------------------------------------------------------

    def local(self, stem: str) -> str:
        self.fresh += 1
        return f"__{stem}_{self.fresh}"

    def family(self, syntax: str, sort: str) -> str:
        return self.names(family_name(*self.table.syntax(syntax).key(sort)))

    def variable(self, syntax: str, sort: str) -> str:
        """The constructor of a sort's variables."""
        return self.names(variable_name(*self.table.syntax(syntax).key(sort)))

    def show(self, syntax: str, sort: str) -> str:
        return f"__notation_show_{self.sorts[self.table.syntax(syntax).key(sort)]}"

    def passed(self, syntax: str, sort: str, lists: Sequence[str]) -> list[str]:
        """The name lists the printer of a sort takes.

        Parameters
        ----------
        syntax : str
            The signature the caller prints a term of.
        sort : str
            The sort of the printed argument.
        lists : Sequence[str]
            The caller's name lists, one per variable sort of ``syntax``.

        Returns
        -------
        list[str]
            Those of the variables of the signature that declares the
            sort, whose printer knows no others.
        """
        owner = self.table.syntax(syntax).key(sort)[0]
        by_sort = dict(zip(self.spaces(syntax), lists, strict=True))
        return [by_sort[space] for space in self.spaces(owner)]

    def operation(self, syntax: str, sort: str, *members: str) -> str:
        return self.names(member_name(family_name(syntax, sort), *members))

    # -- source ----------------------------------------------------------

    def source(self) -> str:
        parts = [self.names_family(), self.position_family(), self.name_function()]
        for index, production in enumerate(self.productions):
            parts.append(self.parens(index))
            parts.append(self.attempt(index, production))
        for (syntax, sort), _ in self.sorts.items():
            parts.append(self.printer(self.table.syntax(syntax), sort))
            parts.append(
                f"define {self.operation(syntax, sort, 'show')}"
                f"(t : {self.family(syntax, sort)}) : String !{{}} =\n"
                f"{_PAD}let s <- {self.show(syntax, sort)}"
                f"({', '.join(['t', *self.empty(syntax), '0', _ANYWHERE])})\n"
                f"{_PAD}return s\n"
            )
        for info in self.table.syntaxes:
            for inherited in info.signature.inherited:
                sort, owner = inherited.sort, inherited.owner
                if info.is_object(sort):
                    parts.append(
                        f"define {self.operation(info.name, sort, 'show')}"
                        f"(t : {self.family(owner, sort)}) : String !{{}} =\n"
                        f"{_PAD}let s <- {self.operation(owner, sort, 'show')}(t)\n"
                        f"{_PAD}return s\n"
                    )
        return "\n".join(parts)

    def position_family(self) -> str:
        """The family of positions, one constructor per set of admitted productions.

        Returns
        -------
        str
            The declaration.
        """
        constructors = "".join(
            f"{_PAD}constructor {name} : {_POSITION}\n" for name in self.admitted
        )
        return f"family {_POSITION} : Type\n{constructors}"

    def parens(self, index: int) -> str:
        """The computation that decides whether a production is wrapped.

        Parameters
        ----------
        index : int
            The production.

        Returns
        -------
        str
            A case on the position, with a row for each position that admits
            the production without parentheses.
        """
        admitting = [name for name, row in self.admitted.items() if row[index]]
        lines = [f"{_PAD}case position"]
        for name in admitting:
            lines += [f"{_PAD * 2}{name} =>", f"{_PAD * 3}return false"]
        if len(admitting) < len(self.admitted):
            lines += [f"{_PAD * 2}_ =>", f"{_PAD * 3}return true"]
        return (
            f"define __notation_parens_{index}(position : {_POSITION}) : Bool !{{}} =\n"
            + "\n".join(lines)
            + "\n"
        )

    def allowed(self, parent: Production, side: str, child: Production) -> bool:
        if child.fixity == "closed":
            return True
        first = side == "lead"
        elements = parent.elements
        position = 0 if first else len(elements) - 1
        if elements[position].role != "operand":
            return True
        parent_level = self.table.level(parent)
        child_level = self.table.level(child)
        if child_level in self.table.tighter_sets[parent_level]:
            return True
        if child_level != parent_level:
            return False
        if first and (
            parent.fixity == "postfix"
            or (parent.fixity == "infix" and parent.assoc == "left")
        ):
            return child.fixity == "postfix" or (
                child.fixity == "infix" and child.assoc == "left"
            )
        if not first and (
            parent.fixity == "prefix"
            or (parent.fixity == "infix" and parent.assoc == "right")
        ):
            return child.fixity == "prefix" or (
                child.fixity == "infix" and child.assoc == "right"
            )
        return False

    @staticmethod
    def names_family() -> str:
        return (
            f"family {_NAMES} : Type\n"
            f"{_PAD}constructor {_NIL} : {_NAMES}\n"
            f"{_PAD}constructor {_CONS} : String, {_NAMES} -> {_NAMES}\n"
        )

    @staticmethod
    def name_function() -> str:
        return (
            f"define __notation_variable(names : {_NAMES}, index : Int, "
            "free : String) : String !{} =\n"
            f"{_PAD}case names\n"
            f"{_PAD * 2}{_NIL} =>\n"
            f"{_PAD * 3}return free + string(index)\n"
            f"{_PAD * 2}{_CONS}(name, rest) =>\n"
            f"{_PAD * 3}if index == 0 then\n"
            f"{_PAD * 4}return name\n"
            f"{_PAD * 3}else\n"
            f"{_PAD * 4}let found <- __notation_variable(rest, index - 1, free)\n"
            f"{_PAD * 4}return found\n"
        )

    # -- the names in scope ----------------------------------------------

    def spaces(self, syntax: str) -> tuple[str, ...]:
        """The variable sorts of a signature, in a fixed order."""
        return tuple(sorted(variable_sorts(self.table.syntax(syntax))))

    def parameters(self, syntax: str) -> str:
        """The parameters that hold the names in scope, declared."""
        return "".join(
            f"names_{index} : {_NAMES}, " for index in range(len(self.spaces(syntax)))
        )

    def empty(self, syntax: str) -> list[str]:
        """The arguments of a printer outside every binder."""
        return [_NIL for _ in self.spaces(syntax)]

    def extended(self, syntax: str, bound: Sequence[tuple[str, str]]) -> list[str]:
        """The names in scope under binders.

        Parameters
        ----------
        syntax : str
            The signature.
        bound : Sequence[tuple[str, str]]
            The name and sort of each binder, outermost first.

        Returns
        -------
        list[str]
            One name list per variable sort.
        """
        spaces = self.spaces(syntax)
        lists = [f"names_{index}" for index in range(len(spaces))]
        for name, sort in bound:
            position = spaces.index(sort)
            lists[position] = f"{_CONS}({name}, {lists[position]})"
        return lists

    def looked_up(self, syntax: str, sort: str, index: str, lists: list[str]) -> str:
        """The call that names a variable of a sort."""
        spaces = self.spaces(syntax)
        free = "#" if len(spaces) == 1 else f"{sort}#"
        return (
            f"__notation_variable({lists[spaces.index(sort)]}, {index}, {_text(free)})"
        )

    # -- one production --------------------------------------------------

    def attempt(self, index: int, production: Production) -> str:
        family = self.family(production.syntax, production.sort)
        header = (
            f"define __notation_try_{index}(t : {family}, "
            f"{self.parameters(production.syntax)}depth : Int, "
            f"position : {_POSITION}) "
            ": Bool * String !{} =\n"
        )
        holes: dict[str, tuple[str, tuple[str, ...]]] = {}
        binders: dict[str, int] = {}
        lines = self.match(
            production.template,
            "t",
            production,
            (),
            holes,
            binders,
            1,
            lambda depth: self.emit(index, production, holes, binders, depth),
        )
        return header + "\n".join(lines) + "\n"

    def fail(self, depth: int) -> list[str]:
        return [f'{_PAD * depth}return (false, "")']

    def match(
        self,
        template: TemplateNode,
        value: str,
        production: Production,
        stack: tuple[tuple[str, bool], ...],
        holes: dict[str, tuple[str, tuple[str, ...]]],
        binders: dict[str, int],
        depth: int,
        then: _Continuation,
    ) -> list[str]:
        pad = _PAD * depth
        info = self.table.syntax(production.syntax)
        if isinstance(template, TemplateApply):
            constructor = info.signature.constructors[template.op]
            fields = [self.local("field") for _ in template.args]
            pattern = self.names(info.path(constructor))
            if fields:
                pattern = f"{pattern}({', '.join(fields)})"
            lines = [f"{pad}case {value}", f"{pad}{_PAD}{pattern} =>"]
            lines.extend(
                self.arguments(
                    list(zip(template.args, fields, strict=True)),
                    constructor.domain,
                    production,
                    stack,
                    holes,
                    binders,
                    depth + 2,
                    then,
                )
            )
            lines.append(f"{pad}{_PAD}_ =>")
            lines.extend(self.fail(depth + 2))
            return lines
        if isinstance(template, TemplateVariable):
            sort = self.variable_sort(production, template.name)
            own = [
                name
                for name, _ in reversed(stack)
                if self.variable_sort(production, name) == sort
            ]
            position = own.index(template.name)
            if (
                self.table.syntax(production.syntax).signature.sorts[sort].kind
                == "index"
            ):
                lines = [f"{pad}if {value} == {position} then"]
                lines.extend(then(depth + 1))
                lines.append(f"{pad}else")
                lines.extend(self.fail(depth + 1))
                return lines
            index = self.local("index")
            lines = [
                f"{pad}case {value}",
                f"{pad}{_PAD}{self.variable(production.syntax, sort)}({index}) =>",
                f"{pad}{_PAD * 2}if {index} == {position} then",
            ]
            lines.extend(then(depth + 3))
            lines.append(f"{pad}{_PAD * 2}else")
            lines.extend(self.fail(depth + 3))
            lines.append(f"{pad}{_PAD}_ =>")
            lines.extend(self.fail(depth + 2))
            return lines
        if isinstance(template, TemplateLeaf):
            literal = _text(template.text) if template.is_text else str(template.number)
            lines = [f"{pad}if {value} == {literal} then"]
            lines.extend(then(depth + 1))
            lines.append(f"{pad}else")
            lines.extend(self.fail(depth + 1))
            return lines
        assert isinstance(template, TemplateHole)
        item = production.hole(template.name)
        if item.role == "data":
            holes[template.name] = (value, ())
            return then(depth)
        return self.operand(
            template.name, value, item.sort, production, stack, holes, depth, then
        )

    def arguments(
        self,
        pairs: list[tuple[TemplateNode, str]],
        domain: tuple[str, ...],
        production: Production,
        stack: tuple[tuple[str, bool], ...],
        holes: dict[str, tuple[str, tuple[str, ...]]],
        binders: dict[str, int],
        depth: int,
        then: _Continuation,
    ) -> list[str]:
        if not pairs:
            return then(depth)
        (argument, field), rest = pairs[0], pairs[1:]

        def following(inner: int) -> list[str]:
            return self.arguments(
                rest, domain, production, stack, holes, binders, inner, then
            )

        if isinstance(argument, TemplateAbstraction):
            visible = sum(1 for _, seen in stack if seen)
            extended = stack
            for name in argument.names:
                is_hole = name in production.binder_holes
                if is_hole:
                    binders[name] = visible
                    visible += 1
                extended = (*extended, (name, is_hole))
            return self.match(
                argument.body,
                field,
                production,
                extended,
                holes,
                binders,
                depth,
                following,
            )
        return self.match(
            argument, field, production, stack, holes, binders, depth, following
        )

    def operand(
        self,
        hole: str,
        value: str,
        sort: str,
        production: Production,
        stack: tuple[tuple[str, bool], ...],
        holes: dict[str, tuple[str, tuple[str, ...]]],
        depth: int,
        then: _Continuation,
    ) -> list[str]:
        pad = _PAD * depth
        lines: list[str] = []
        current = value
        inside: Counter[str] = Counter()
        owner = self.table.syntax(production.syntax).signature.owner(sort)
        movable = variable_sorts(self.table.syntax(owner))
        for name, visible in reversed(stack):
            variable = self.variable_sort(production, name)
            kept = inside[variable]
            if visible:
                inside[variable] += 1
            if visible or variable not in movable:
                continue
            occurs = self.local("occurs")
            lines.append(
                f"{pad}let {occurs} <- "
                f"{self.operation(production.syntax, sort, 'occurs', variable)}"
                f"({current}, {kept})"
            )
            lines.append(f"{pad}if {occurs} then")
            lines.extend(self.fail(depth + 1))
            lines.append(f"{pad}else")
            depth += 1
            pad = _PAD * depth
            strengthened = self.local("strengthened")
            lines.append(
                f"{pad}let {strengthened} <- "
                f"{self.operation(production.syntax, sort, 'shift', variable)}"
                f"({current}, {kept}, 0 - 1)"
            )
            current = strengthened
        visible_names = tuple(name for name, seen in stack if seen)
        previous = holes.get(hole)
        if previous is None:
            holes[hole] = (current, visible_names)
            lines.extend(then(depth))
            return lines
        equal = self.local("equal")
        lines.append(
            f"{pad}let {equal} <- "
            f"{self.operation(production.syntax, sort, 'eq')}({previous[0]}, {current})"
        )
        lines.append(f"{pad}if {equal} then")
        lines.extend(then(depth + 1))
        lines.append(f"{pad}else")
        lines.extend(self.fail(depth + 1))
        return lines

    def variable_sort(self, production: Production, name: str) -> str:
        info = self.table.syntax(production.syntax)
        found = _binder_sort(production.template, name, info)
        assert found is not None
        return found

    def emit(
        self,
        index: int,
        production: Production,
        holes: Mapping[str, tuple[str, tuple[str, ...]]],
        binders: Mapping[str, int],
        depth: int,
    ) -> list[str]:
        pad = _PAD * depth
        lines: list[str] = []
        pieces: list[str] = []
        trailing = False
        count = len(production.elements)
        position = -1
        for item in production.items:
            if item.role != "space":
                position += 1
            leading, ending = piece_edges(item)
            if trailing and leading:
                pieces.append('" "')
            trailing = ending
            if item.role == "space":
                pieces.append(_text(item.text))
            elif item.role == "token":
                pieces.append(_text(item.before + item.text + item.after))
            elif item.role == "binder":
                pieces.append(f'"x" + string(depth + {binders[item.text]})')
            elif item.role == "data":
                field, _ = holes[item.text]
                if self.data_is_text(production, item.sort):
                    pieces.append(f"{_QUOTE} + {field} + {_QUOTE}")
                else:
                    pieces.append(f"string({field})")
            else:
                field, visible = holes[item.text]
                place = _ANYWHERE
                if position == 0:
                    place = self.positions[index, "lead"]
                elif position == count - 1:
                    place = self.positions[index, "trail"]
                printed = self.local("printed")
                scope = self.extended(
                    production.syntax,
                    [
                        (
                            f'"x" + string(depth + {binders[name]})',
                            self.variable_sort(production, name),
                        )
                        for name in visible
                    ],
                )
                lines.append(
                    f"{pad}let {printed} <- {self.show(production.syntax, item.sort)}"
                    f"({', '.join([field, *self.passed(production.syntax, item.sort, scope)])}, "
                    f"depth + {len(visible)}, {place})"
                )
                pieces.append(printed)
        text = " + ".join(pieces) if pieces else '""'
        wrap = self.local("wrap")
        lines.append(f"{pad}let {wrap} <- __notation_parens_{index}(position)")
        lines.append(f"{pad}if {wrap} then")
        lines.append(f'{pad}{_PAD}return (true, "(" + {text} + ")")')
        lines.append(f"{pad}else")
        lines.append(f"{pad}{_PAD}return (true, {text})")
        return lines

    def data_is_text(self, production: Production, sort: str) -> bool:
        info = self.table.syntax(production.syntax)
        return info.signature.sorts[sort].value_type == "String"

    # -- one sort --------------------------------------------------------

    def printer(self, info: SyntaxInfo, sort: str) -> str:
        """The computations that print a sort.

        Parameters
        ----------
        info : SyntaxInfo
            The signature that declares the sort.
        sort : str
            The sort.

        Returns
        -------
        str
            One computation per production of the sort, most specific first,
            each calling the next when its production does not fit, then the
            one that writes the constructor application.
        """
        family = self.family(info.name, sort)
        first = self.show(info.name, sort)
        ranked = sorted(
            (
                (index, production)
                for index, production in enumerate(self.productions)
                if self.table.syntax(production.syntax).key(production.sort)
                == (info.name, sort)
            ),
            key=lambda pair: (-_size(pair[1].template), pair[1].order),
        )
        names = [first, *(f"{first}_{rank + 1}" for rank in range(len(ranked)))]
        passed = ", ".join(["t", *self.extended(info.name, ()), "depth", "position"])
        bodies = [
            [
                f"{_PAD}let attempt <- __notation_try_{index}({passed})",
                f"{_PAD}if attempt[0] then",
                f"{_PAD * 2}return attempt[1]",
                f"{_PAD}else",
                f"{_PAD * 2}let printed <- {following}({passed})",
                f"{_PAD * 2}return printed",
            ]
            for (index, _), following in zip(ranked, names[1:], strict=True)
        ]
        bodies.append(self.fallback(info, sort, 1))
        return "\n".join(
            f"define {name}(t : {family}, {self.parameters(info.name)}depth : Int, "
            f"position : {_POSITION}) : String !{{}} =\n" + "\n".join(body) + "\n"
            for name, body in zip(names, bodies, strict=True)
        )

    def fallback(self, info: SyntaxInfo, sort: str, depth: int) -> list[str]:
        pad = _PAD * depth
        lines = [f"{pad}case t"]
        if sort in variable_sorts(info):
            index = self.local("index")
            name = self.local("name")
            lines.append(f"{pad}{_PAD}{self.variable(info.name, sort)}({index}) =>")
            lines.append(
                f"{pad}{_PAD * 2}let {name} <- "
                f"{self.looked_up(info.name, sort, index, self.extended(info.name, ()))}"
            )
            lines.append(f"{pad}{_PAD * 2}return {name}")
        for constructor in info.signature.constructors_t:
            if constructor.codomain != sort:
                continue
            local = written_member(constructor)
            fields = [self.local("field") for _ in constructor.domain]
            pattern = self.names(info.path(constructor))
            if fields:
                pattern = f"{pattern}({', '.join(fields)})"
            lines.append(f"{pad}{_PAD}{pattern} =>")
            inner = _PAD * (depth + 2)
            if not fields:
                lines.append(f"{inner}return {_text(local)}")
                continue
            parts: list[str] = []
            for position, field in enumerate(fields):
                argument_sort = constructor.domain[position]
                bound = constructor.bound_at(position)
                declared = info.signature.sorts[argument_sort]
                scope = self.extended(
                    info.name,
                    [
                        (f'"x" + string(depth + {k})', variable.sort)
                        for k, variable in enumerate(bound)
                    ],
                )
                if declared.kind == "index" and argument_sort in self.spaces(info.name):
                    printed = self.local("printed")
                    lines.append(
                        f"{inner}let {printed} <- "
                        f"{self.looked_up(info.name, argument_sort, field, scope)}"
                    )
                    parts.append(printed)
                    continue
                if declared.kind != "object":
                    if declared.value_type != "String":
                        parts.append(f"string({field})")
                    else:
                        parts.append(f"{_QUOTE} + {field} + {_QUOTE}")
                    continue
                printed = self.local("printed")
                lines.append(
                    f"{inner}let {printed} <- {self.show(info.name, argument_sort)}"
                    f"({', '.join([field, *self.passed(info.name, argument_sort, scope)])}, "
                    f"depth + {len(bound)}, {_ANYWHERE})"
                )
                if bound:
                    names = ' + " " + '.join(
                        f'"x" + string(depth + {k})' for k in range(len(bound))
                    )
                    parts.append(f'{names} + ". " + {printed}')
                else:
                    parts.append(printed)
            joined = ' + ", " + '.join(parts)
            lines.append(f'{inner}return {_text(local + "(")} + {joined} + ")"')
        return lines


type _Continuation = Callable[[int], list[str]]


def _binder_sort(template: TemplateNode, name: str, info: SyntaxInfo) -> str | None:
    if isinstance(template, TemplateApply):
        constructor = info.signature.constructors[template.op]
        for position, argument in enumerate(template.args):
            if isinstance(argument, TemplateAbstraction):
                if name in argument.names:
                    variable = constructor.bound_at(position)[
                        argument.names.index(name)
                    ]
                    return variable.sort
                found = _binder_sort(argument.body, name, info)
            else:
                found = _binder_sort(argument, name, info)
            if found is not None:
                return found
    return None


def _size(template: TemplateNode) -> int:
    if isinstance(template, TemplateApply):
        return 1 + sum(_size(argument) for argument in template.args)
    if isinstance(template, TemplateAbstraction):
        return _size(template.body)
    if isinstance(template, TemplateHole):
        return 0
    return 1


def printer_statements(
    table: NotationTable, *, line: int, col: int
) -> tuple[Statement, ...]:
    """The generated ``Show`` instances of the sorts a table covers.

    Parameters
    ----------
    table : NotationTable
        The program's active notations at the end of its root module.
    line, col : int
        Where the ``open notation`` statement that completed the table
        stands; every generated node is located there, so a diagnostic
        about the instances points at the source that asked for them.

    Returns
    -------
    tuple[Statement, ...]
        The computations, ``Sig.S.show`` for every object sort of every
        signature the table covers, and their helpers.
    """
    generator = _Generator(table)
    source = generator.source()
    module = parse(source, file_path="<notation printer>")
    flat = {**generator.names.flat, _QUOTE_TEXT: '"'}
    return tuple(
        _relocate(_rename(statement, flat), line, col)
        for statement in module.statements
    )


def _relocate(statement: Statement, line: int, col: int) -> Statement:
    """A generated statement with every node located at one position.

    Parameters
    ----------
    statement : Statement
        The statement, located in its generated source.
    line, col : int
        The position.

    Returns
    -------
    Statement
        The statement, every ``line`` and ``col`` set to the position.
    """
    moved = _relocate_value(statement, line, col)
    assert isinstance(moved, Statement)
    return moved


def _relocate_value(node: SyntaxValue, line: int, col: int) -> SyntaxValue:
    if isinstance(node, tuple):
        return tuple(_relocate_value(item, line, col) for item in node)
    if not isinstance(node, dx.Model):
        return node
    fields = type(node).__field_specs__
    changes: dict[str, SyntaxValue] = {}
    for name in fields:
        if name == "line":
            changes[name] = line
        elif name == "col":
            changes[name] = col
        else:
            value = getattr(node, name)
            moved = _relocate_value(value, line, col)
            if moved is not value:
                changes[name] = moved
    return node.with_(**changes) if changes else node


def _rename(statement: Statement, flat: Mapping[str, str]) -> Statement:
    renamed = _rename_value(statement, flat)
    assert isinstance(renamed, Statement)
    return renamed


def _rename_value(node: SyntaxValue, flat: Mapping[str, str]) -> SyntaxValue:
    if isinstance(node, str):
        return flat.get(node, node)
    if isinstance(node, tuple):
        return tuple(_rename_value(item, flat) for item in node)
    if not isinstance(node, dx.Model):
        return node
    changes: dict[str, SyntaxValue] = {}
    for name in type(node).__field_specs__:
        value = getattr(node, name)
        renamed = _rename_value(value, flat)
        if renamed != value:
            changes[name] = renamed
    return node.with_(**changes) if changes else node


__all__ = ["printer_statements"]
