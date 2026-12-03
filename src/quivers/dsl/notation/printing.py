"""Printing terms through the active notations.

A de Bruijn term prints through the production whose template matches it
most specifically (the largest template; ties go to the earlier active
production), with every hole printed recursively. A hole under a binder
the template introduces itself matches only a subterm that does not
mention that binder, which is then strengthened past it; so printing is
the inverse of expansion, and reading the printed text back gives the
term again. Bound variables are named by their binder hole's name, renamed
apart from every name in scope, every nullary constructor, and every word
token. Parentheses appear exactly where the precedence DAG forbids a
production in an operand position, and a constructor no production
matches prints as ``Op(...)``, which quotations also read.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel

from quivers.dsl.notation.hygiene import variable_sorts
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
    is_word,
    piece_edges,
)
from quivers.qiec.names import split_module
from quivers.structural.binding import BOUND_VAR
from quivers.structural.signature import Term, TermArg


class _Binder(dx.Model):
    """A binder of a template during matching."""

    name: str
    visible: bool


class _Operand(ValueModel):
    """What one operand hole matched."""

    term: Term = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    binders: tuple[str, ...] = ()


def _rename(
    term: Term,
    signature: SyntaxInfo,
    mapping: Sequence[int | None],
    outer_shift: int,
    depth: int = 0,
) -> Term | None:
    """Reindex the free variables of a term.

    Parameters
    ----------
    term : Term
        The term.
    signature : SyntaxInfo
        Its signature, for binding arities.
    mapping : Sequence[int | None]
        For each of the innermost ``len(mapping)`` free variables, its new
        index, or ``None`` when it must not occur.
    outer_shift : int
        What every free variable beyond those gains (negative to drop).
    depth : int
        The binders of the term passed so far.

    Returns
    -------
    Term | None
        The reindexed term, or ``None`` when a forbidden variable occurs.
    """
    if term.op == BOUND_VAR:
        (index,) = term.args
        assert isinstance(index, int)
        if index < depth:
            return term
        free = index - depth
        if free < len(mapping):
            target = mapping[free]
            if target is None:
                return None
            return Term(op=BOUND_VAR, args=(target + depth,))
        return Term(op=BOUND_VAR, args=(index + outer_shift,))
    constructor = signature.signature.constructors.get(term.op)
    args: list[TermArg] = []
    for position, argument in enumerate(term.args):
        if not isinstance(argument, Term):
            args.append(argument)
            continue
        inner = depth + (len(constructor.bound_at(position)) if constructor else 0)
        renamed = _rename(argument, signature, mapping, outer_shift, inner)
        if renamed is None:
            return None
        args.append(renamed)
    return Term(op=term.op, args=tuple(args))


def _template_size(template: TemplateNode) -> int:
    if isinstance(template, TemplateApply):
        return 1 + sum(_template_size(argument) for argument in template.args)
    if isinstance(template, TemplateAbstraction):
        return _template_size(template.body)
    if isinstance(template, TemplateHole):
        return 0
    return 1


class _Matcher:
    """Match one production's template against a term."""

    def __init__(self, production: Production, info: SyntaxInfo) -> None:
        self.production = production
        self.info = info
        self.operands: dict[str, _Operand] = {}
        self.leaves: dict[str, str] = {}

    def run(self, term: Term) -> bool:
        return self.match(self.production.template, term, ())

    def match(
        self, template: TemplateNode, term: TermArg, binders: tuple[_Binder, ...]
    ) -> bool:
        if isinstance(template, TemplateLeaf):
            if isinstance(term, Term):
                return False
            expected: str | int = template.text if template.is_text else template.number
            return type(term) is type(expected) and term == expected
        if isinstance(template, TemplateHole):
            item = self.production.hole(template.name)
            if item.role == "data":
                if isinstance(term, Term) or isinstance(term, bool):
                    return False
                text = f'"{term}"' if isinstance(term, str) else str(term)
                previous = self.leaves.get(template.name)
                if previous is not None and previous != text:
                    return False
                self.leaves[template.name] = text
                return True
            if not isinstance(term, Term):
                return False
            return self.operand(template.name, term, binders)
        if not isinstance(term, Term):
            return False
        if isinstance(template, TemplateVariable):
            if term.op != BOUND_VAR:
                return False
            (index,) = term.args
            assert isinstance(index, int)
            for position, binder in enumerate(reversed(binders)):
                if binder.name == template.name:
                    return index == position
            return False
        assert isinstance(template, TemplateApply)
        if term.op != template.op or len(term.args) != len(template.args):
            return False
        for argument, child in zip(template.args, term.args, strict=True):
            if isinstance(argument, TemplateAbstraction):
                extended = (
                    *binders,
                    *(
                        _Binder(name=name, visible=name in self.production.binder_holes)
                        for name in argument.names
                    ),
                )
                if not self.match(argument.body, child, extended):
                    return False
                continue
            if not self.match(argument, child, binders):
                return False
        return True

    def operand(self, hole: str, term: Term, binders: tuple[_Binder, ...]) -> bool:
        mapping: list[int | None] = []
        visible = 0
        for binder in reversed(binders):
            if binder.visible:
                mapping.append(visible)
                visible += 1
            else:
                mapping.append(None)
        strengthened = _rename(term, self.info, mapping, visible - len(binders))
        if strengthened is None:
            return False
        names = tuple(binder.name for binder in binders if binder.visible)
        previous = self.operands.get(hole)
        if previous is not None:
            return previous.term == strengthened and previous.binders == names
        self.operands[hole] = _Operand(term=strengthened, binders=names)
        return True


class _Printed(dx.Model):
    """A printed subterm and the production at its top."""

    text: str
    production: str = ""


class _Printer:
    """Print terms through one notation table."""

    def __init__(self, table: NotationTable, *, level: bool = False) -> None:
        self.table = table
        self.level = level
        self.reserved = set(table.word_tokens)
        for info in table.syntaxes:
            for constructor in info.signature.constructors_t:
                self.reserved.add(split_module(constructor.name)[1])
        self.ranked: dict[tuple[str, str], list[Production]] = {}
        for production in table.productions:
            key = (production.syntax, production.sort)
            self.ranked.setdefault(key, []).append(production)
        for productions in self.ranked.values():
            productions.sort(key=lambda p: (-_template_size(p.template), p.order))

    def fresh(self, base: str, taken: Sequence[str]) -> str:
        if not is_word(base):
            base = "x"
        candidate = base
        counter = 0
        while candidate in taken or candidate in self.reserved:
            counter += 1
            candidate = f"{base}{counter}"
        return candidate

    def print(
        self, term: Term, info: SyntaxInfo, sort: str, names: tuple[str, ...]
    ) -> _Printed:
        if term.op == BOUND_VAR:
            (index,) = term.args
            assert isinstance(index, int)
            if index < len(names):
                return _Printed(text=names[len(names) - 1 - index])
            return _Printed(text=f"#{index - len(names)}")
        for production in self.ranked.get((info.name, sort), []):
            found = _Matcher(production, info)
            if found.run(term):
                return self.production(production, found, info, names)
        return self.constructor(term, info, names)

    def production(
        self,
        production: Production,
        found: _Matcher,
        info: SyntaxInfo,
        names: tuple[str, ...],
    ) -> _Printed:
        chosen: dict[str, str] = {}
        taken = list(names)
        outside = binder_levels(production.template, production.binder_holes)
        for item in production.items:
            if item.role == "binder":
                if self.level:
                    name = f"x{len(names) + outside[item.text]}"
                else:
                    name = self.fresh(item.text, taken)
                chosen[item.text] = name
                taken.append(name)
        text = ""
        trailing = False
        count = len(production.elements)
        position = -1
        for item in production.items:
            if item.role != "space":
                position += 1
            leading, ending = piece_edges(item)
            if item.role == "space":
                piece = item.text
            elif item.role == "token":
                piece = item.before + item.text + item.after
            elif item.role == "binder":
                piece = chosen[item.text]
            elif item.role == "data":
                piece = found.leaves[item.text]
            else:
                operand = found.operands[item.text]
                scope = names + tuple(chosen[name] for name in operand.binders)
                printed = self.print(operand.term, info, item.sort, scope)
                piece = printed.text
                outer = (position == 0, position == count - 1)
                if printed.production and not self.allowed(
                    production, outer, printed.production
                ):
                    piece = f"({piece})"
            if trailing and leading:
                text += " "
            text += piece
            trailing = ending
        return _Printed(text=text, production=production.qualified)

    def allowed(
        self,
        parent: Production,
        outer: tuple[bool, bool],
        child: str,
    ) -> bool:
        inner = next(p for p in self.table.productions if p.qualified == child)
        if inner.fixity == "closed":
            return True
        first, last = outer
        if not first and not last:
            return True
        parent_level = self.table.level(parent)
        child_level = self.table.level(inner)
        if child_level in self.table.tighter_sets[parent_level]:
            return True
        if child_level != parent_level:
            return False
        if (
            first
            and parent.fixity in ("postfix", "infix")
            and (parent.fixity == "postfix" or parent.assoc == "left")
        ):
            return inner.fixity == "postfix" or (
                inner.fixity == "infix" and inner.assoc == "left"
            )
        if (
            last
            and parent.fixity in ("prefix", "infix")
            and (parent.fixity == "prefix" or parent.assoc == "right")
        ):
            return inner.fixity == "prefix" or (
                inner.fixity == "infix" and inner.assoc == "right"
            )
        return False

    def constructor(
        self, term: Term, info: SyntaxInfo, names: tuple[str, ...]
    ) -> _Printed:
        constructor = info.signature.constructors[term.op]
        local = split_module(term.op)[1]
        if not term.args:
            return _Printed(text=local)
        parts: list[str] = []
        for position, argument in enumerate(term.args):
            bound = constructor.bound_at(position)
            if not isinstance(argument, Term):
                parts.append(
                    f'"{argument}"' if isinstance(argument, str) else str(argument)
                )
                continue
            if bound:
                taken = list(names)
                fresh: list[str] = []
                for variable in bound:
                    name = (
                        f"x{len(taken)}"
                        if self.level
                        else self.fresh(variable.name, taken)
                    )
                    taken.append(name)
                    fresh.append(name)
                body = self.print(
                    argument, info, constructor.domain[position], names + tuple(fresh)
                )
                parts.append(f"{' '.join(fresh)}. {body.text}")
                continue
            parts.append(
                self.print(argument, info, constructor.domain[position], names).text
            )
        return _Printed(text=f"{local}({', '.join(parts)})")


def binder_levels(template: TemplateNode, holes: frozenset[str]) -> dict[str, int]:
    """How many binder holes enclose each binder hole of a template.

    Parameters
    ----------
    template : TemplateNode
        A production's template.
    holes : frozenset[str]
        Its binder holes.

    Returns
    -------
    dict[str, int]
        For each binder hole, the binder holes of abstractions around it.
    """
    found: dict[str, int] = {}

    def visit(node: TemplateNode, outside: int) -> None:
        if isinstance(node, TemplateApply):
            for argument in node.args:
                visit(argument, outside)
        elif isinstance(node, TemplateAbstraction):
            inner = outside
            for name in node.names:
                if name in holes:
                    found[name] = inner
                    inner += 1
            visit(node.body, inner)

    visit(template, 0)
    return found


def print_term(
    term: Term,
    table: NotationTable,
    syntax: str,
    sort: str,
    context: Sequence[str] = (),
    *,
    naming: Literal["fresh", "level"] = "fresh",
) -> str:
    """The text of a term in the active notations.

    Parameters
    ----------
    term : Term
        The de Bruijn term.
    table : NotationTable
        The active notations.
    syntax : str
        The flat name of the term's signature.
    sort : str
        The term's sort.
    context : Sequence[str]
        Names of the term's free variables, outermost first. When it is
        not empty the text starts with the quotation context ``x, y ⊢``.
    naming : Literal["fresh", "level"]
        ``"fresh"`` names a bound variable by its binder hole, renamed
        apart from every name in scope; ``"level"`` names it ``x`` followed
        by its de Bruijn level, as the generated ``Show`` instances do.

    Returns
    -------
    str
        The text, which a quotation reads back to the same term.
    """
    info = table.syntax(syntax)
    printer = _Printer(table, level=naming == "level")
    printed = printer.print(term, info, sort, tuple(context)).text
    if context:
        return f"{', '.join(context)} ⊢ {printed}"
    return printed


def printable_sorts(table: NotationTable) -> frozenset[tuple[str, str]]:
    """The signature sorts some active production builds or binds.

    Parameters
    ----------
    table : NotationTable
        The active notations.

    Returns
    -------
    frozenset[tuple[str, str]]
        Each signature's flat name with one of its sorts.
    """
    found = {(production.syntax, production.sort) for production in table.productions}
    for info in table.syntaxes:
        found |= {(info.name, sort) for sort in variable_sorts(info)}
    return frozenset(found)


__all__ = ["binder_levels", "print_term", "printable_sorts"]
