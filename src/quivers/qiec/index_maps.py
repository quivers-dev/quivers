"""Checked homomorphisms between closed index sorts."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cached_property
from types import MappingProxyType

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.kinds import IndexSort, UserIndexSort
from quivers.qiec.substitution import StaticSubstitution, substitute_index
from quivers.qiec.types import (
    IndexConstructor,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    index_sort,
    index_variables,
)


class IndexMapClause(QiecModel):
    """The image of an index constructor.

    Parameters
    ----------
    constructor
        The name of a constructor of the source sort.
    parameters
        Names for the mapped arguments, in the source constructor's order.
    body
        A term of the target sort over those parameters.
    """

    constructor: str
    parameters: tuple[str, ...]
    body: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class IndexMap(QiecModel):
    """A structural map between two closed index sorts.

    Each clause uses the images of its recursive children and the
    unchanged values of its natural-number fields. Clauses
    can omit, reorder, or duplicate those images. A caller using a partial
    map must establish coverage of all the source terms it maps.

    Parameters
    ----------
    source
        The sort of the terms to map.
    target
        The sort of their images.
    clauses
        At most one clause per constructor of the source sort.
    total
        Require a clause for every constructor of the source sort.

    Raises
    ------
    didactic.api.ValidationError
        If a total map is missing clauses or a clause has invalid parameters
        or a malformed body.
    """

    source: UserIndexSort = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    target: UserIndexSort = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    clauses: tuple[IndexMapClause, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    total: bool = True

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the constructor coverage and the scope of each clause.

        Raises
        ------
        ValueError
            If a total map is missing clauses, a constructor has several
            clauses, or a clause has the wrong parameters or a malformed body.
        """
        checked: dict[str, IndexMapClause] = {}
        for clause in self.clauses:
            constructor = clause.constructor
            arity = self.source.constructor_arity(constructor)
            if constructor in checked:
                raise ValueError(f"duplicate index map clause for {constructor!r}")
            if len(clause.parameters) != arity:
                raise ValueError(
                    f"index map clause for {constructor!r} expects {arity} parameters, "
                    f"got {len(clause.parameters)}"
                )
            parameters = frozenset(clause.parameters)
            if "" in parameters or len(parameters) != arity:
                raise ValueError(
                    f"index map clause for {constructor!r} needs distinct nonempty parameters"
                )
            scope = {
                parameter: self.target if field == self.source else field
                for parameter, field in zip(
                    clause.parameters,
                    self.source.argument_sorts(constructor, arity),
                    strict=True,
                )
            }
            body = _target_term(clause.body, self.target, scope)
            checked[constructor] = (
                clause if body is clause.body else clause.with_(body=body)
            )
        missing = tuple(
            name for name in self.source.constructors if name not in checked
        )
        if self.total and missing:
            raise ValueError(
                "missing index map clauses for " + ", ".join(map(repr, missing))
            )
        self._normalize_field(
            "clauses",
            tuple(
                checked[name] for name in self.source.constructors if name in checked
            ),
        )

    @cached_property
    def _by_constructor(self) -> Mapping[str, IndexMapClause]:
        """Index the validated clauses by source constructor.

        Returns
        -------
        Mapping[str, IndexMapClause]
            The read-only table of clauses.
        """
        return MappingProxyType({clause.constructor: clause for clause in self.clauses})

    def image(
        self,
        term: IndexTerm,
        variables: Mapping[IndexVariable, IndexTerm] | None = None,
    ) -> IndexTerm:
        """Map a constructor tree or an open term.

        Parameters
        ----------
        term
            A term of the source sort.
        variables
            An image for each source variable in the term. A rigid
            variable is matched by identity.

        Returns
        -------
        IndexTerm
            The term's image in the target sort.

        Raises
        ------
        ValueError
            If a term has the wrong sort or a source variable or constructor
            has no image.
        """
        images: dict[IndexVariable, IndexTerm] = {}
        for variable, value in (variables or {}).items():
            if not isinstance(variable, IndexVariable) or variable.sort != self.source:
                raise ValueError(
                    f"index map variables must belong to source sort {self.source.name!r}"
                )
            images[variable] = _target_term(value, self.target)

        def visit(node: IndexTerm) -> IndexTerm:
            """Map a source node using the checked clauses and variable images.

            Parameters
            ----------
            node
                The source term to map.

            Returns
            -------
            IndexTerm
                The node's image in the target sort.

            Raises
            ------
            ValueError
                If the node has the wrong sort or has no variable image
                or constructor clause.
            """
            if (
                not isinstance(node, IndexVariable | IndexLiteral | IndexConstructor)
                or node.sort != self.source
            ):
                raise ValueError(
                    f"expected an index of source sort {self.source.name!r}"
                )
            if isinstance(node, IndexVariable):
                if node not in images:
                    raise ValueError(
                        f"no image for source index variable {node.name!r}"
                    )
                return images[node]
            name = node.value if isinstance(node, IndexLiteral) else node.name
            assert isinstance(name, str)
            clause = self._by_constructor.get(name)
            if clause is None:
                raise ValueError(
                    f"missing index map clauses for {name!r} in {self.source.name!r}"
                )
            if isinstance(node, IndexLiteral):
                return clause.body

            arguments = tuple(
                visit(argument) if field == self.source else argument
                for argument, field in zip(
                    node.arguments,
                    self.source.argument_sorts(name, len(node.arguments)),
                    strict=True,
                )
            )
            substitution = StaticSubstitution(
                indices=tuple(zip(clause.parameters, arguments, strict=True))
            )
            return substitute_index(clause.body, substitution)

        return visit(term)


def _target_term(
    term: IndexTerm,
    target: UserIndexSort,
    parameters: Mapping[str, IndexSort] | None = None,
) -> IndexTerm:
    """Check a target term and write nullary constructors as literals.

    Parameters
    ----------
    term
        A clause body or a variable image.
    target
        The sort the term must inhabit.
    parameters
        Names and sorts in scope in a clause body, or None for an open image.

    Returns
    -------
    IndexTerm
        The checked term in canonical constructor form.

    Raises
    ------
    ValueError
        If the term has the wrong sort or mentions an unbound parameter.
    """
    if index_sort(term) != target:
        raise ValueError(f"expected an index of target sort {target.name!r}")
    if parameters is not None:
        for variable in index_variables(term):
            if variable.identity is not None or variable.name not in parameters:
                raise ValueError(f"unbound index map parameter {variable.name!r}")
            if parameters[variable.name] != variable.sort:
                raise ValueError(
                    f"index map parameter {variable.name!r} has the wrong sort"
                )
    if not isinstance(term, IndexConstructor):
        return term
    if not term.arguments:
        return IndexLiteral(value=term.name, sort=target)
    arguments = tuple(
        _target_term(arg, target, parameters) if field == target else arg
        for arg, field in zip(
            term.arguments,
            target.argument_sorts(term.name, len(term.arguments)),
            strict=True,
        )
    )
    return term if arguments == term.arguments else term.with_(arguments=arguments)


__all__: list[str] = []
