"""Composition of a syntax with the syntaxes it extends.

``syntax S extends A, B`` declares the sorts, constructors and equations of
``S`` over those of ``A`` and ``B``. The signature of ``S`` is their union:
each extended syntax contributes its members once, however many ways it is
reached. A sort of ``A`` in ``S`` is the sort ``A`` declares, so a term
built in ``A`` is a term of ``S``, and ``S.Formula`` and ``A.Formula`` name
one type.

One type has one set of values and one equality. An extension therefore
adds terms and equations to the sorts it declares, and leaves the sorts it
inherits as they are: a constructor of ``S`` builds a term of a sort ``S``
declares, a binder of ``S`` binds a variable of an inherited sort only when
the extended syntax has variables of that sort, and an equation of ``S``
equates terms of a sort ``S`` declares.

`compose_syntaxes` records on every extension the declarations it extends
(`SyntaxDecl.bases`), reads the names its body leaves bare among the
inherited members, and names each inherited sort by the syntax that
declares it wherever the program names it.

A sort line ``G : object extends F`` declares a new sort with the
constructors of the inherited sort ``F`` and those the syntax adds. The
``extends`` lines of a syntax are one map of sorts. Each constructor into a
mapped sort is copied with the map applied to its result, its arguments and
the variables it binds, which makes the inclusion of the extended syntaxes a
morphism of signatures, and each equation of a mapped sort is copied as its
image. The copies are members of the extension: the inherited sort keeps its
constructors and its values.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from quivers.dsl.ast_nodes import Module, Statement, SyntaxDecl
from quivers.dsl.ast_nodes.structural import (
    ArgumentDecl,
    ConstructorDecl,
    EdgeKindDecl,
    EquationDecl,
    SortDecl,
    VertexKindDecl,
)
from quivers.dsl.ast_nodes.notation import NotationDecl
from quivers.dsl.structure_terms import rename_identifiers
from quivers.qiec.names import member_name, split_module
from quivers.structural.families import VARIABLE_MEMBER
from quivers.structural.patterns import PatternSyntax

type _Member = SortDecl | ConstructorDecl | EquationDecl | VertexKindDecl | EdgeKindDecl
type _Position = tuple[int, int]

_FORMS: tuple[tuple[str, Callable[[SyntaxDecl], tuple[_Member, ...]]], ...] = (
    ("sort", lambda syntax: syntax.sorts),
    ("constructor", lambda syntax: syntax.constructors),
    ("equation", lambda syntax: syntax.equations),
    ("vertex kind", lambda syntax: syntax.vertex_kinds),
    ("edge kind", lambda syntax: syntax.edge_kinds),
)
"""Each form of member with how a declaration lists it."""


class SyntaxExtensionError(ValueError):
    """An extension that is no signature over the syntaxes it extends.

    Parameters
    ----------
    message : str
        What is wrong.
    position : tuple of int and int
        The line and column of the offending declaration.
    related : tuple of (position, str)
        The line and column of each declaration it conflicts with, and
        what the position declares, as a diagnostic names it.
    """

    def __init__(
        self,
        message: str,
        position: _Position,
        related: tuple[tuple[_Position, str], ...] = (),
    ) -> None:
        super().__init__(message)
        self.message = message
        self.line, self.col = position
        self.related = related

    def describe(self, locate: Callable[[int, int], str]) -> str:
        """The message with the related positions written out.

        Parameters
        ----------
        locate : Callable
            How a line and a column are written.

        Returns
        -------
        str
            The message, naming where each conflicting declaration is.
        """
        return self.message + "".join(
            f"; {declared} is declared at {locate(*position)}"
            for position, declared in self.related
        )

    def __str__(self) -> str:
        """The message, with each related position as a line and a column.

        Returns
        -------
        str
            The message.
        """
        return self.describe(lambda line, col: f"line {line}, col {col}")


def compose_syntaxes(module: Module) -> Module:
    """Give every extension the declarations it extends.

    Parameters
    ----------
    module : Module
        A flat module.

    Returns
    -------
    Module
        The module itself when no syntax extends another. Otherwise each
        extension holds, in `SyntaxDecl.bases`, the declarations it
        extends, each once and after those it extends itself; an argument
        or an equation of the extension that writes an inherited sort or
        constructor bare names it; and every name of an inherited sort
        through the extension, as ``S.Formula`` or ``S.Term.var``, is the
        name the declaring syntax gives it.

    Raises
    ------
    SyntaxExtensionError
        If an extended name is no syntax, a syntax extends itself, two
        members of different declarations share a name, or the extension
        adds a term or an equation to an inherited sort.
    """
    declared = {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, SyntaxDecl)
    }
    for syntax in declared.values():
        for sort in syntax.sorts:
            if sort.extends is not None and not syntax.extends:
                raise SyntaxExtensionError(
                    f"syntax {_written(syntax.name)!r}: sort {sort.name!r} extends "
                    f"{sort.extends!r}, and the syntax extends no syntax that could "
                    "declare it; write the syntax after its name, as in "
                    f"`syntax {_written(syntax.name)} extends A`",
                    (sort.line, sort.col),
                )
    if not any(syntax.extends for syntax in declared.values()):
        return module
    composed: dict[str, SyntaxDecl] = {}
    for name in declared:
        _compose(name, declared, composed, ())
    renaming: dict[str, str] = {}
    for syntax in composed.values():
        for base in syntax.bases:
            for sort in base.sorts:
                renaming[member_name(syntax.name, sort.name)] = member_name(
                    base.name, sort.name
                )
                renaming[member_name(syntax.name, sort.name, VARIABLE_MEMBER)] = (
                    member_name(base.name, sort.name, VARIABLE_MEMBER)
                )

    def rewritten(statement: Statement) -> Statement:
        placed = statement
        if isinstance(statement, SyntaxDecl):
            placed = composed[statement.name]
        elif isinstance(statement, NotationDecl) and statement.syntax in composed:
            placed = _named_templates(statement, composed[statement.syntax])
        return rename_identifiers(placed, renaming)

    return module.with_(
        statements=tuple(rewritten(statement) for statement in module.statements),
        tests=tuple(rename_identifiers(test, renaming) for test in module.tests),
        experiments=tuple(
            rename_identifiers(experiment, renaming)
            for experiment in module.experiments
        ),
    )


def _compose(
    name: str,
    declared: Mapping[str, SyntaxDecl],
    composed: dict[str, SyntaxDecl],
    active: tuple[str, ...],
) -> SyntaxDecl:
    """Compose one syntax after the syntaxes it extends.

    Parameters
    ----------
    name : str
        The syntax.
    declared : Mapping of str to SyntaxDecl
        The syntaxes as written.
    composed : dict of str to SyntaxDecl
        The syntaxes composed so far; gains this one.
    active : tuple of str
        The extensions being composed, outermost first.

    Returns
    -------
    SyntaxDecl
        The syntax with its bases.

    Raises
    ------
    SyntaxExtensionError
        As `compose_syntaxes` does.
    """
    done = composed.get(name)
    if done is not None:
        return done
    syntax = declared[name]
    where = (syntax.line, syntax.col)
    if name in active:
        cycle = " extends ".join(
            repr(_written(item)) for item in (*active[active.index(name) :], name)
        )
        raise SyntaxExtensionError(f"a syntax extends itself: {cycle}", where)
    bases: dict[str, SyntaxDecl] = {}
    for extended in syntax.extends:
        if extended not in declared:
            raise SyntaxExtensionError(
                f"syntax {_written(name)!r} extends {_written(extended)!r}, which "
                "names no syntax",
                where,
            )
        base = _compose(extended, declared, composed, (*active, name))
        for part in (*base.bases, base.with_(bases=())):
            bases.setdefault(part.name, part)
    inherited = tuple(bases.values())
    placed = syntax.with_(bases=inherited)
    if inherited:
        placed = _read_bare_names(_extend_sorts(placed))
        _check_names(placed)
        _check_additions(placed)
    composed[name] = placed
    return placed


def _written(name: str) -> str:
    """A name as its own module writes it.

    Parameters
    ----------
    name : str
        A flat name.

    Returns
    -------
    str
        The name without its module.
    """
    return split_module(name)[1]


def _read_bare_names(syntax: SyntaxDecl) -> SyntaxDecl:
    """Read the inherited members the body of an extension names bare.

    A member of the syntax takes a bare name before the module's scope
    does, so an argument sort resolved to a type of that scope is read
    back as the inherited sort.

    Parameters
    ----------
    syntax : SyntaxDecl
        An extension with its bases.

    Returns
    -------
    SyntaxDecl
        The extension, its inherited members named as their declarations
        name them.
    """
    sorts = {sort.name for base in syntax.bases for sort in base.sorts}
    names = _ConstructorNames(syntax)

    def argument(item: ArgumentDecl) -> ArgumentDecl:
        if item.written is not None and item.written in sorts:
            return item.with_(sort=item.written, written=None)
        return item

    return syntax.with_(
        constructors=tuple(
            constructor.with_(
                arguments=tuple(argument(item) for item in constructor.arguments)
            )
            for constructor in syntax.constructors
        ),
        equations=tuple(
            equation.with_(
                left=names.term(equation.left, None, frozenset()),
                right=names.term(equation.right, None, frozenset()),
            )
            for equation in syntax.equations
        ),
    )


def _bare(constructor: ConstructorDecl) -> str:
    """The name a constructor is written with where its sort is known.

    Parameters
    ----------
    constructor : ConstructorDecl
        The constructor.

    Returns
    -------
    str
        Its name without its module, and for a copy without its sort.
    """
    return _written(constructor.member)


class _ConstructorNames:
    """The constructors the body of an extension can name.

    A bare name is a constructor of the sort its place expects. At the head
    of an equation or a template no sort is expected, and a name that
    constructors of two sorts share is written with its sort there.

    Parameters
    ----------
    syntax : SyntaxDecl
        A syntax with its bases and the copies of its extending sorts.
    """

    def __init__(self, syntax: SyntaxDecl) -> None:
        self.syntax = syntax
        self.bare: dict[str, list[ConstructorDecl]] = {}
        self.qualified: dict[str, ConstructorDecl] = {}
        self.by_name: dict[str, ConstructorDecl] = {}
        for part in syntax.parts:
            for constructor in part.constructors:
                self.bare.setdefault(_bare(constructor), []).append(constructor)
                self.by_name[constructor.name] = constructor
                self.qualified[
                    member_name(constructor.codomain, _bare(constructor))
                ] = constructor

    def term(
        self, node: PatternSyntax, expected: str | None, bound: frozenset[str]
    ) -> PatternSyntax:
        """A written term with its constructors named in full.

        Parameters
        ----------
        node : PatternSyntax
            The term.
        expected : str or None
            The sort its place requires, or ``None`` where any is allowed.
        bound : frozenset of str
            The names a binder or a hole takes.

        Returns
        -------
        PatternSyntax
            The term.

        Raises
        ------
        SyntaxExtensionError
            If a bare name is a constructor of two sorts and its place
            requires neither.
        """
        if node.kind == "abstract":
            scope = bound | frozenset(node.names)
            return node.with_(
                args=tuple(self.term(child, expected, scope) for child in node.args)
            )
        found: ConstructorDecl | None = None
        if node.kind in ("name", "apply") and node.name not in bound:
            found = self.read(node, expected)
        sorts: tuple[str | None, ...] = (None,) * len(node.args)
        if found is not None and len(found.arguments) == len(node.args):
            sorts = found.domain
        return node.with_(
            args=tuple(
                self.term(child, sort, bound)
                for child, sort in zip(node.args, sorts, strict=True)
            ),
            name=node.name if found is None else found.name,
        )

    def read(self, node: PatternSyntax, expected: str | None) -> ConstructorDecl | None:
        """The constructor a name stands for.

        Parameters
        ----------
        node : PatternSyntax
            The name or the application.
        expected : str or None
            The sort its place requires, or ``None`` where any is allowed.

        Returns
        -------
        ConstructorDecl or None
            The constructor, or ``None`` for a name of no constructor.

        Raises
        ------
        SyntaxExtensionError
            If the name is a constructor of two sorts and its place
            requires neither.
        """
        exact = self.by_name.get(node.name) or self.qualified.get(node.name)
        shared = self.bare.get(node.name, [])
        if len(shared) < 2:
            return shared[0] if shared else exact
        fitting = [item for item in shared if item.codomain == expected]
        if fitting:
            return fitting[0]
        spelled = " or ".join(
            f"`{member_name(item.codomain, node.name)}`" for item in shared
        )
        raise SyntaxExtensionError(
            f"syntax {_written(self.syntax.name)!r}: {node.name!r} is a constructor "
            f"of the sorts {' and '.join(repr(item.codomain) for item in shared)}, "
            f"and its place requires neither; write {spelled}",
            (node.line or self.syntax.line, node.col),
        )


def _named_templates(notation: NotationDecl, syntax: SyntaxDecl) -> NotationDecl:
    """A notation whose templates name inherited constructors in full.

    Parameters
    ----------
    notation : NotationDecl
        The notation.
    syntax : SyntaxDecl
        Its syntax, composed.

    Returns
    -------
    NotationDecl
        The notation.
    """
    names = _ConstructorNames(syntax)
    return notation.with_(
        productions=tuple(
            production.with_(
                template=names.term(
                    production.template,
                    None,
                    frozenset(
                        item.hole for item in production.items if item.hole is not None
                    ),
                )
            )
            for production in notation.productions
        )
    )


def _extend_sorts(syntax: SyntaxDecl) -> SyntaxDecl:
    """Give each extending sort the constructors and equations it inherits.

    Parameters
    ----------
    syntax : SyntaxDecl
        An extension with its bases.

    Returns
    -------
    SyntaxDecl
        The extension with the copies before the members its body adds.

    Raises
    ------
    SyntaxExtensionError
        If a sort extends one that is not an inherited object sort, two
        sorts extend one, or a sort of a mutually recursive group is
        extended without the others.
    """
    extending = [sort for sort in syntax.sorts if sort.extends is not None]
    if not extending:
        return syntax
    added = tuple(item for item in syntax.constructors if item.copies is None)
    stated = tuple(item for item in syntax.equations if item.copies is None)
    title = f"syntax {_written(syntax.name)!r}"
    owner = {sort.name: (base, sort) for base in syntax.bases for sort in base.sorts}
    renamed: dict[str, SortDecl] = {}
    for sort in extending:
        target = sort.extends
        assert target is not None
        where = (sort.line, sort.col)
        if sort.kind != "object":
            raise SyntaxExtensionError(
                f"{title}: sort {sort.name!r} is of kind {sort.kind!r}, which has no "
                "constructors to extend; an extending sort is an `object`",
                where,
            )
        if target not in owner:
            raise SyntaxExtensionError(
                f"{title}: sort {sort.name!r} extends {target!r}, which is no sort "
                "of the syntaxes it extends",
                where,
            )
        base, declaration = owner[target]
        there = (
            (declaration.line, declaration.col),
            f"the sort {target!r} of {_written(base.name)!r}",
        )
        if declaration.kind != "object":
            raise SyntaxExtensionError(
                f"{title}: sort {sort.name!r} extends {target!r}, which is of kind "
                f"{declaration.kind!r} and has no constructors",
                where,
                (there,),
            )
        earlier = renamed.setdefault(target, sort)
        if earlier is not sort:
            raise SyntaxExtensionError(
                f"{title}: sorts {earlier.name!r} and {sort.name!r} both extend "
                f"{target!r}, so a copied argument of that sort has two readings; "
                "declare one of them in a syntax of its own",
                where,
                (((earlier.line, earlier.col), f"the sort {earlier.name!r}"),),
            )
    inherited = tuple(
        constructor for base in syntax.bases for constructor in base.constructors
    )
    for target, sort in renamed.items():
        missing = sorted(_recursive_group(target, inherited) - set(renamed))
        if missing:
            raise SyntaxExtensionError(
                f"{title}: sort {sort.name!r} extends {target!r}, whose terms and "
                f"those of {', '.join(repr(name) for name in missing)} contain each "
                "other and have one fold; extend "
                f"{'them' if len(missing) > 1 else 'it'} too",
                (sort.line, sort.col),
                tuple(
                    (
                        (owner[name][1].line, owner[name][1].col),
                        f"the sort {name!r} of {_written(owner[name][0].name)!r}",
                    )
                    for name in missing
                ),
            )

    def image(name: str) -> str:
        return renamed[name].name if name in renamed else name

    def copy(constructor: ConstructorDecl) -> ConstructorDecl:
        module, _ = split_module(syntax.name)
        prefix = f"{module}:" if module else ""
        sort = renamed[constructor.codomain]
        return constructor.with_(
            name=prefix + member_name(sort.name, _bare(constructor)),
            arguments=tuple(
                item.with_(
                    sort=image(item.sort),
                    binds=tuple(
                        variable.with_(sort=image(variable.sort))
                        for variable in item.binds
                    ),
                )
                for item in constructor.arguments
            ),
            codomain=sort.name,
            copies=prefix + _bare(constructor),
            line=sort.line,
            col=sort.col,
        )

    copied = {
        constructor.name: copy(constructor)
        for constructor in inherited
        if constructor.codomain in renamed
    }

    def mapped(node: PatternSyntax) -> PatternSyntax:
        named = node.kind in ("name", "apply") and node.name in copied
        return node.with_(
            name=copied[node.name].name if named else node.name,
            args=tuple(mapped(child) for child in node.args),
        )

    equations = tuple(
        equation.with_(
            name=member_name(sort, equation.copies or equation.name),
            left=mapped(equation.left),
            right=mapped(equation.right),
            copies=equation.copies or equation.name,
        )
        for base in syntax.bases
        for equation in base.equations
        for sort in _equated_sort(equation, copied)
    )
    return syntax.with_(
        constructors=(*copied.values(), *added),
        equations=(*equations, *stated),
    )


def _equated_sort(
    equation: EquationDecl, copied: Mapping[str, ConstructorDecl]
) -> tuple[str, ...]:
    """The extending sort whose terms the image of an equation equates.

    Parameters
    ----------
    equation : EquationDecl
        An inherited equation.
    copied : Mapping of str to ConstructorDecl
        The copy of each constructor into an extended sort, by its name.

    Returns
    -------
    tuple of str
        The sort, or nothing for an equation of a sort that is not extended.
    """
    for side in (equation.left, equation.right):
        if side.kind in ("name", "apply") and side.name in copied:
            return (copied[side.name].codomain,)
    return ()


def _recursive_group(sort: str, constructors: tuple[ConstructorDecl, ...]) -> set[str]:
    """The sorts whose terms contain terms of a sort and are contained in them.

    Parameters
    ----------
    sort : str
        The sort.
    constructors : tuple of ConstructorDecl
        The constructors.

    Returns
    -------
    set of str
        The sorts, the given one included.
    """
    edges: dict[str, set[str]] = {}
    for constructor in constructors:
        reached = edges.setdefault(constructor.codomain, set())
        for item in constructor.arguments:
            reached.add(item.sort)
            reached.update(variable.sort for variable in item.binds)

    def reach(start: str) -> set[str]:
        seen: set[str] = set()
        pending = [start]
        while pending:
            for following in edges.get(pending.pop(), set()) - seen:
                seen.add(following)
                pending.append(following)
        return seen

    return {sort} | {name for name in reach(sort) if sort in reach(name)}


def _check_names(syntax: SyntaxDecl) -> None:
    """Require the members of an extension's declarations to have own names.

    Parameters
    ----------
    syntax : SyntaxDecl
        An extension with its bases.

    Raises
    ------
    SyntaxExtensionError
        If two declarations each have a member of one form under one name,
        or a constructor of one takes a type whose name is a sort of
        another.
    """
    parts = (*syntax.bases, syntax)
    for form, members in _FORMS:
        found: dict[str, tuple[SyntaxDecl, _Member]] = {}
        for part in parts:
            for member in members(part):
                name = _written(member.name)
                earlier = found.setdefault(name, (part, member))
                if earlier[0].name == part.name:
                    continue
                raise _clash(syntax, form, name, earlier, (part, member))
    for part in parts:
        own = {sort.name for sort in _reached_sorts(part, syntax.bases)}
        for constructor in part.constructors:
            for item in constructor.arguments:
                if item.sort in own:
                    continue
                for other in parts:
                    for sort in other.sorts:
                        if sort.name == item.sort:
                            raise SyntaxExtensionError(
                                f"syntax {_written(syntax.name)!r}: constructor "
                                f"{_written(constructor.name)!r} of syntax "
                                f"{_written(part.name)!r} takes the type "
                                f"{item.sort!r}, whose name is a sort of syntax "
                                f"{_written(other.name)!r}; rename the sort",
                                (syntax.line, syntax.col),
                                (((sort.line, sort.col), f"the sort {sort.name!r}"),),
                            )


def _reached_sorts(
    part: SyntaxDecl, bases: tuple[SyntaxDecl, ...]
) -> tuple[SortDecl, ...]:
    """The sorts a declaration's constructors may name.

    Parameters
    ----------
    part : SyntaxDecl
        A declaration of a composition.
    bases : tuple of SyntaxDecl
        The composition's bases, which hold every syntax ``part`` extends.

    Returns
    -------
    tuple of SortDecl
        Its own sorts and those of the syntaxes it extends.
    """
    by_name = {base.name: base for base in bases}
    found: list[SortDecl] = []
    seen: set[str] = set()
    pending = [part]
    while pending:
        current = pending.pop()
        if current.name in seen:
            continue
        seen.add(current.name)
        found.extend(current.sorts)
        pending.extend(by_name[name] for name in current.extends)
    return tuple(found)


def _clash(
    syntax: SyntaxDecl,
    form: str,
    name: str,
    earlier: tuple[SyntaxDecl, _Member],
    later: tuple[SyntaxDecl, _Member],
) -> SyntaxExtensionError:
    """The refusal of two members of one name.

    Parameters
    ----------
    syntax : SyntaxDecl
        The extension.
    form : str
        The members' form, in words.
    name : str
        The shared name.
    earlier, later : tuple of SyntaxDecl and member
        The two members with the syntaxes that declare them.

    Returns
    -------
    SyntaxExtensionError
        The refusal, at the extension's own member when it declares one of
        them and at the extension otherwise.
    """
    first, conflicting = earlier
    second, member = later
    there = (
        (conflicting.line, conflicting.col),
        f"the {form} {name!r} of {_written(first.name)!r}",
    )
    if second.name == syntax.name:
        return SyntaxExtensionError(
            f"syntax {_written(syntax.name)!r} declares the {form} {name!r}, which "
            f"it already has from syntax {_written(first.name)!r}",
            (member.line, member.col),
            (there,),
        )
    return SyntaxExtensionError(
        f"syntax {_written(syntax.name)!r} has two {form}s {name!r}, one from syntax "
        f"{_written(first.name)!r} and one from syntax {_written(second.name)!r}",
        (syntax.line, syntax.col),
        (
            there,
            (
                (member.line, member.col),
                f"the {form} {name!r} of {_written(second.name)!r}",
            ),
        ),
    )


def _check_additions(syntax: SyntaxDecl) -> None:
    """Require an extension to leave the sorts it inherits as they are.

    Parameters
    ----------
    syntax : SyntaxDecl
        An extension with its bases.

    Raises
    ------
    SyntaxExtensionError
        If one of its constructors builds a term of an inherited sort, one
        of its binders gives variables to an inherited object sort that
        has none, or one of its equations equates terms of an inherited
        sort.
    """
    owner = {sort.name: (base, sort) for base in syntax.bases for sort in base.sorts}
    bound = {
        variable.sort
        for base in syntax.bases
        for constructor in base.constructors
        for item in constructor.arguments
        for variable in item.binds
    }
    title = f"syntax {_written(syntax.name)!r}"
    reason = (
        "a term of an inherited sort is a term of the syntax that declares the sort"
    )

    def refusal(message: str, sort: str, position: _Position) -> SyntaxExtensionError:
        base, declaration = owner[sort]
        return SyntaxExtensionError(
            f"{title}: {message}",
            position,
            (
                (
                    (declaration.line, declaration.col),
                    f"the sort {sort!r} of {_written(base.name)!r}",
                ),
            ),
        )

    for constructor in syntax.constructors:
        where = (constructor.line, constructor.col)
        written = _written(constructor.name)
        if constructor.codomain in owner:
            sort = constructor.codomain
            base = _written(owner[sort][0].name)
            raise refusal(
                f"constructor {written!r} builds a term of the sort {sort!r} of "
                f"syntax {base!r}, and {reason}; declare the constructor in "
                f"{base!r}, or give {title} a sort of its own with a constructor "
                f"that takes {sort!r}",
                sort,
                where,
            )
        for item in constructor.arguments:
            for variable in item.binds:
                sort = variable.sort
                if (
                    sort in owner
                    and owner[sort][1].kind == "object"
                    and sort not in bound
                ):
                    base = _written(owner[sort][0].name)
                    raise refusal(
                        f"constructor {written!r} binds {variable.name!r} of the "
                        f"sort {sort!r} of syntax {base!r}, which has no variables: "
                        f"no constructor of {base!r} binds one, and {reason}; "
                        f"bind {sort!r} in a constructor of {base!r}, or give "
                        f"{title} a sort of its own with a constructor that takes "
                        f"{sort!r}, and bind that sort",
                        sort,
                        where,
                    )
    codomains = {
        constructor.name: constructor.codomain
        for part in (*syntax.bases, syntax)
        for constructor in part.constructors
    }
    for equation in syntax.equations:
        where = (equation.line, equation.col)
        heads = [
            codomains[side.name]
            for side in (equation.left, equation.right)
            if side.kind in ("name", "apply") and side.name in codomains
        ]
        if not heads:
            raise SyntaxExtensionError(
                f"{title}: equation {equation.name!r} has no constructor at the "
                "head of a side, so it equates terms of every sort, the inherited "
                "ones included; an extension equates terms of the sorts it declares",
                where,
            )
        for sort in heads:
            if sort in owner:
                base = _written(owner[sort][0].name)
                raise refusal(
                    f"equation {equation.name!r} equates terms of the sort {sort!r} "
                    f"of syntax {base!r}, whose values have one equality wherever "
                    f"they are used; state the equation in {base!r}, or give {title} "
                    f"a sort of its own with a constructor that takes {sort!r}, and "
                    "equate terms of that sort",
                    sort,
                    where,
                )


__all__ = ["SyntaxExtensionError", "compose_syntaxes"]
