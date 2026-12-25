"""A theory read as a module signature, and a view into a signature as laws.

A theory without dependent sorts states what a module signature states: its
sorts are abstract families, its operations pure computations over them,
and its equations laws. `state_theory` writes that signature, so that a
theory bounds a module parameter, a signature includes one, and a model of
one is a module that matches it.

A view from a theory to a signature reads the theory in the signature's own
families and computations. `state_view` writes the images of the theory's
equations, which every module matching the signature then owes.

Both are written as a signature's source, which the module system reads as
it reads any other, so a theory used as a signature means what the
signature written by hand does. Each line of the source has the place in
the program it comes from.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    QiecComputationSpec,
    QiecTypeName,
    ViewDecl,
)
from quivers.dsl.theories.instances import signature_theory
from quivers.dsl.theories.presentation import is_dependent, operations_of, sorts_of
from quivers.dsl.theories.values import Member, MemberKind, TheoryError, TheoryValue
from quivers.dsl.theories.views import elaborate_view
from quivers.qiec._json import JsonValue
from quivers.structural.patterns import PatternSyntax

STATED_NAME = "Stated"
"""The name of the signature a stated source declares."""

LITERAL_WORDS = frozenset({"true", "false", "unit"})
"""The words a law reads as values, which no variable of one is named."""


class Place(dx.Model):
    """Where a line of a stated source comes from.

    Attributes
    ----------
    line, col : int
        A flat line and a column of it.
    """

    line: int
    col: int


class StatedLaw(dx.Model):
    """A law of a stated source and the name diagnostics give it.

    Attributes
    ----------
    name : str
        Its name in the source.
    origin : str
        The flat name of the theory that declares it.
    local : str
        Its name there.
    via : str
        The view it is the image under, empty for a theory's own.
    """

    name: str
    origin: str
    local: str
    via: str = ""


class StatedSource(dx.Model):
    """A signature's source written from a theory or a view.

    Attributes
    ----------
    text : str
        One signature declaration.
    places : tuple[Place, ...]
        Where each line comes from.
    laws : tuple[StatedLaw, ...]
        Its laws, in order.
    """

    text: str
    places: tuple[Place, ...]
    laws: tuple[StatedLaw, ...] = ()

    def place(self, line: int) -> Place:
        """Where a line of the source comes from.

        Parameters
        ----------
        line : int
            A line of the source, from 1.

        Returns
        -------
        Place
            Its place in the program.
        """
        return self.places[min(max(line, 1), len(self.places)) - 1]

    def law(self, name: str) -> StatedLaw:
        """The law of a name in the source.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        StatedLaw
            The law.

        Raises
        ------
        KeyError
            If the source has none.
        """
        for law in self.laws:
            if law.name == name:
                return law
        raise KeyError(name)


class _Law(dx.Model):
    """A theory's law over the operations of a signature.

    Attributes
    ----------
    member : Member
        The law's declaration.
    left, right : PatternSyntax
        Its sides; a rule ``l ~> r`` states the equation ``l = r``.
    """

    member: Member
    left: PatternSyntax
    right: PatternSyntax


def _member(value: TheoryValue, kind: MemberKind, name: str) -> Member:
    """The member of a theory with one name.

    Parameters
    ----------
    value : TheoryValue
        The theory.
    kind : MemberKind
        Its kind.
    name : str
        Its name in the flat theory.

    Returns
    -------
    Member
        The member.

    Raises
    ------
    KeyError
        If the theory has none.
    """
    member = value.member(kind, name)
    if member is None:
        raise KeyError(name)
    return member


def _written(term: JsonValue) -> PatternSyntax:
    """A serialized term as a term over names.

    Parameters
    ----------
    term : JsonValue
        A variable or an application, as panproto serializes it.

    Returns
    -------
    PatternSyntax
        A name for a variable, and an application otherwise.

    Raises
    ------
    TypeError
        If the term is neither.
    """
    if isinstance(term, dict):
        variable = term.get("Var")
        if isinstance(variable, str):
            return PatternSyntax(kind="name", name=variable)
        application = term.get("App")
        if isinstance(application, dict):
            head, arguments = application.get("op"), application.get("args")
            if isinstance(head, str) and isinstance(arguments, list):
                return PatternSyntax(
                    kind="apply", name=head, args=tuple(map(_written, arguments))
                )
    raise TypeError(f"the term {term!r} is neither a variable nor an application")


def _laws(value: TheoryValue) -> Iterator[_Law]:
    """The equations and rules of a theory.

    Parameters
    ----------
    value : TheoryValue
        The theory.

    Yields
    ------
    _Law
        Each, its equations first.
    """
    kinds: tuple[tuple[MemberKind, Sequence[JsonValue]], ...] = (
        ("eq", value.theory.eqs),
        ("rule", value.theory.directed_eqs),
    )
    for kind, laws in kinds:
        for law in laws:
            if not isinstance(law, dict) or not isinstance(law.get("name"), str):
                raise TypeError(f"the law {law!r} of {value.name!r} has no name")
            yield _Law(
                member=_member(value, kind, str(law["name"])),
                left=_written(law["lhs"]),
                right=_written(law["rhs"]),
            )


def _variables(term: PatternSyntax) -> Iterator[str]:
    """The variables of a term, each occurrence in order."""
    if term.kind == "name":
        yield term.name
    for argument in term.args:
        yield from _variables(argument)


def _substituted(
    term: PatternSyntax, values: Mapping[str, PatternSyntax]
) -> PatternSyntax:
    """A term with terms in place of its variables."""
    if term.kind == "name":
        return values.get(term.name, term)
    return term.with_(args=tuple(_substituted(item, values) for item in term.args))


def _fresh(law: _Law, taken: Collection[str]) -> _Law:
    """A law whose variables are none of the names given.

    Parameters
    ----------
    law : _Law
        The law.
    taken : Collection[str]
        The names no variable may have: a name a law writes is a
        computation when the signature declares one.

    Returns
    -------
    _Law
        The law, each variable of a taken name given another.
    """
    variables = dict.fromkeys((*_variables(law.left), *_variables(law.right)))
    used = {*variables, *taken}
    renames: dict[str, PatternSyntax] = {}
    for variable in variables:
        if variable not in taken:
            continue
        number = 1
        while f"{variable}_{number}" in used:
            number += 1
        used.add(f"{variable}_{number}")
        renames[variable] = PatternSyntax(kind="name", name=f"{variable}_{number}")
    return law.with_(
        left=_substituted(law.left, renames), right=_substituted(law.right, renames)
    )


def _text(term: PatternSyntax) -> str:
    """A term as a law writes it: a constant is called, ``zero()``."""
    if term.kind == "name":
        return term.name
    return f"{term.name}({', '.join(map(_text, term.args))})"


class _Writer:
    """Collects the lines of a stated source with their places.

    Parameters
    ----------
    place : Place
        Where the theory or view is declared.
    """

    def __init__(self, place: Place) -> None:
        self.lines = [f"signature {STATED_NAME}"]
        self.places = [place]
        self.laws: list[StatedLaw] = []

    def write(self, line: str, place: Place) -> None:
        """Add one line of the body.

        Parameters
        ----------
        line : str
            The line, indented below the declaration.
        place : Place
            Where it comes from.
        """
        self.lines.append(f"    {line}")
        self.places.append(place)

    def operation(
        self, name: str, inputs: Sequence[str], output: str, place: Place
    ) -> None:
        """Specify a function as a pure computation.

        Parameters
        ----------
        name : str
            Its name.
        inputs : Sequence[str]
            Its parameters' types.
        output : str
            Its result's type.
        place : Place
            Where it comes from.
        """
        parameters = ", ".join(
            f"x{index} : {sort}" for index, sort in enumerate(inputs)
        )
        self.write(f"define {name}({parameters}) : {output} !{{}}", place)

    def equations(
        self,
        laws: Sequence[_Law],
        taken: Collection[str],
        place: Callable[[Member], Place],
        via: str = "",
    ) -> None:
        """Write the laws as an ``equations`` block, none when there are none.

        Parameters
        ----------
        laws : Sequence[_Law]
            The laws.
        taken : Collection[str]
            The computations in scope.
        place : Callable[[Member], Place]
            Where a law comes from.
        via : str
            The view the laws are images under.
        """
        for index, law in enumerate(laws):
            if not index:
                self.write("equations", place(law.member))
            fresh = _fresh(law, {*taken, *LITERAL_WORDS})
            name = f"law{index}"
            self.write(
                f"    {name} : {_text(fresh.left)} = {_text(fresh.right)}",
                place(law.member),
            )
            self.laws.append(
                StatedLaw(
                    name=name, origin=law.member.origin, local=law.member.local, via=via
                )
            )

    def source(self) -> StatedSource:
        """The source written so far."""
        return StatedSource(
            text="\n".join(self.lines) + "\n",
            places=tuple(self.places),
            laws=tuple(self.laws),
        )


def unstatable(value: TheoryValue, name: str) -> str | None:
    """Why no signature states a theory, if none does.

    Parameters
    ----------
    value : TheoryValue
        The theory.
    name : str
        Its name as the program writes it.

    Returns
    -------
    str | None
        The reason, or ``None`` for a theory a signature states: one whose
        sorts take no elements as parameters.
    """
    if not is_dependent(value.theory):
        return None
    return (
        f"theory {name!r} has sorts that depend on the elements of other sorts, "
        "and a signature's families are indexed by static terms alone, so the "
        "theory does not state a signature"
    )


def state_theory(value: TheoryValue) -> StatedSource:
    """Write a theory as a signature.

    Parameters
    ----------
    value : TheoryValue
        The elaborated theory, with every theory it includes, which a
        signature states (`unstatable`).

    Returns
    -------
    StatedSource
        A signature with an abstract family per sort, a pure computation
        per operation, and a law per equation and rule.
    """
    writer = _Writer(Place(line=value.line, col=value.col))
    for sort in sorts_of(value.theory):
        member = _member(value, "sort", sort)
        writer.write(f"family {sort} : Type", Place(line=member.line, col=member.col))
    operations = operations_of(value.theory)
    for operation, (_, inputs, output) in operations.items():
        member = _member(value, "op", operation)
        writer.operation(
            operation, inputs, output, Place(line=member.line, col=member.col)
        )
    writer.equations(
        tuple(_laws(value)),
        operations,
        lambda member: Place(line=member.line, col=member.col),
    )
    return writer.source()


def _function(
    specification: QiecComputationSpec,
) -> tuple[tuple[str, ...], str] | None:
    """A computation's types, when it is a function between named types.

    Parameters
    ----------
    specification : QiecComputationSpec
        The computation, as its signature states it.

    Returns
    -------
    tuple[tuple[str, ...], str] | None
        Its parameters' types and its result's; ``None`` if it has static
        parameters or effects, or a type that is not a name.
    """
    result = specification.result_type
    if (
        specification.binders
        or specification.effects.entries
        or specification.effects.tail is not None
        or not isinstance(result, QiecTypeName)
    ):
        return None
    inputs: list[str] = []
    for parameter in specification.parameters:
        if not isinstance(parameter.type_expr, QiecTypeName):
            return None
        inputs.append(parameter.type_expr.name)
    return tuple(inputs), result.name


def state_view(
    decl: ViewDecl,
    domain: TheoryValue,
    name: str,
    families: Sequence[str],
    computations: Mapping[str, QiecComputationSpec],
) -> StatedSource:
    """Write the laws a view from a theory states of a signature.

    A signature is satisfied by the modules that match it, so a view into
    one states that each of them, read through the view, is a model of the
    theory.

    Parameters
    ----------
    decl : ViewDecl
        The view.
    domain : TheoryValue
        The theory it starts from.
    name : str
        The theory's name as the program writes it.
    families : Sequence[str]
        The signature's families without parameters.
    computations : Mapping[str, QiecComputationSpec]
        The signature's computations.

    Returns
    -------
    StatedSource
        A signature with the computations the images call and the image of
        each equation and rule, located at the view.

    Raises
    ------
    TheoryError
        If the theory states no signature, the view is not a morphism of
        its sorts and operations into the signature's, an image calls a
        computation that is not a function between named types, or the view
        assumes an equation, which every matching module is checked
        against.
    """
    reason = unstatable(domain, name)
    if reason is not None:
        raise TheoryError(reason, decl.line, decl.col)
    if decl.assumptions:
        assumption = decl.assumptions[0]
        raise TheoryError(
            f"view {decl.name!r} assumes the equation {assumption.equation!r}, and "
            f"{decl.codomain!r} is a signature, whose modules are each checked "
            "against every equation of the view; remove the assumption",
            assumption.line,
            assumption.col,
        )
    functions = {
        name: function
        for name, specification in computations.items()
        if (function := _function(specification)) is not None
    }
    for mapping in decl.mappings:
        pending = [mapping.target]
        while pending:
            term = pending.pop()
            if term.name in computations and term.name not in functions:
                raise TheoryError(
                    f"view {decl.name!r} sends {mapping.source.name!r} to a term "
                    f"that calls {term.name!r}, and an operation of a theory is a "
                    f"function between sorts: {term.name!r} of {decl.codomain!r} "
                    "has static parameters or effects, or a type that is not a name",
                    mapping.line,
                    mapping.col,
                )
            pending.extend(term.args)
    sorts = dict.fromkeys(
        (*families, *(sort for i, o in functions.values() for sort in (*i, o)))
    )
    codomain = signature_theory(
        decl.codomain,
        tuple(sorts),
        tuple((name, i, o) for name, (i, o) in functions.items()),
        (),
        {},
        line=decl.line,
        col=decl.col,
    )
    morphism = elaborate_view(decl, domain, codomain).morphism
    images = {
        mapping.source.name: (
            tuple(variable.name for variable in mapping.source.args),
            mapping.target,
        )
        for mapping in decl.mappings
        if mapping.source.name in morphism.derived_terms
    }

    def called(term: PatternSyntax, variables: Collection[str]) -> PatternSyntax:
        """A derived term with each constant of the signature an application."""
        if term.kind == "name" and term.name not in variables:
            return PatternSyntax(kind="apply", name=term.name)
        return term.with_(args=tuple(called(item, variables) for item in term.args))

    def image(term: PatternSyntax) -> PatternSyntax:
        """The image of a term over the theory's operations."""
        if term.kind == "name":
            return term
        arguments = tuple(map(image, term.args))
        if term.name in images:
            variables, body = images[term.name]
            return _substituted(
                called(body, variables), dict(zip(variables, arguments, strict=True))
            )
        renamed = morphism.op_renames.get(term.name, term.name)
        return term.with_(name=renamed, args=arguments)

    place = Place(line=decl.line, col=decl.col)
    writer = _Writer(place)
    for family in families:
        writer.write(f"family {family} : Type", place)
    for name, (inputs, output) in functions.items():
        writer.operation(name, inputs, output, place)
    writer.equations(
        tuple(
            law.with_(left=image(law.left), right=image(law.right))
            for law in _laws(domain)
        ),
        functions,
        lambda _: place,
        decl.name,
    )
    return writer.source()


__all__: list[str] = []
