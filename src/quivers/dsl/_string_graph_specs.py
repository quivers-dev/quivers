"""Elaborate checked graph topology declarations from named relation specs."""

from __future__ import annotations

from collections.abc import Mapping

import didactic.api as dx

from quivers.dsl._relation_specs import (
    AuthoredRelationSpec,
    _alphabet,
    _cascade,
    relation_declarations,
    specialize_relations,
)
from quivers.dsl.ast_nodes import (
    Module,
    QiecStringGraphDecl,
)
from quivers.dsl.ast_nodes.declarations import ObjectDecl
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.relation_cascades import RelationCascadeSpec
from quivers.qiec.relations import RationalRelationSpec
from quivers.qiec.string_graphs import StringFactorGraphSpec


def _fixed_word(
    variable: str,
    word: tuple[int | str, ...] | None,
    symbols: tuple[str, ...] | None,
) -> tuple[int, ...] | None:
    """Read a variable's fixed word as symbol indices.

    Parameters
    ----------
    variable : str
        The variable.
    word : tuple or None
        Its fixed word, each symbol an index or a name, or None.
    symbols : tuple of str or None
        The names of its alphabet's symbols, or None for an alphabet that
        names none.

    Returns
    -------
    tuple of int or None
        The word's symbol indices, or None.

    Raises
    ------
    ValueError
        If a name is not a symbol of the alphabet, or the alphabet names
        no symbols.
    """
    if word is None:
        return None
    indices = []
    for symbol in word:
        if isinstance(symbol, int):
            indices.append(symbol)
            continue
        if symbols is None:
            raise ValueError(
                f"variable {variable!r} names the symbol {symbol!r}, but its "
                "alphabet names no symbols; write the symbol's index"
            )
        if symbol not in symbols:
            raise ValueError(
                f"variable {variable!r} names {symbol!r}, which is not a symbol "
                f"of its alphabet ({', '.join(symbols)})"
            )
        indices.append(symbols.index(symbol))
    return tuple(indices)


def authored_string_graph_specs(
    syntax: Module,
    relations: Mapping[str, AuthoredRelationSpec],
    file_path: str,
) -> dict[str, StringFactorGraphSpec]:
    """Build checked graph specifications in source declaration order."""
    objects = {
        name: statement
        for statement in syntax.statements
        if isinstance(statement, ObjectDecl)
        for name in statement.names
    }
    syntax = specialize_relations(syntax, file_path)
    declarations = relation_declarations(syntax.statements)
    primitive = {
        name: relation
        for name, relation in relations.items()
        if isinstance(relation, RationalRelationSpec)
    }
    graphs: dict[str, StringFactorGraphSpec] = {}
    for declaration in syntax.statements:
        if not isinstance(declaration, QiecStringGraphDecl):
            continue
        try:
            if declaration.name in graphs:
                raise ValueError(
                    f"duplicate authored string graph {declaration.name!r}"
                )
            variables = []
            for variable in declaration.variables:
                alphabet, symbols = _alphabet(variable.alphabet, objects)
                variables.append(
                    (
                        variable.name,
                        alphabet.name,
                        alphabet.cardinality,
                        _fixed_word(variable.name, variable.observed, symbols),
                    )
                )
            used: dict[str, RationalRelationSpec | RelationCascadeSpec] = {}
            for factor in declaration.factors:
                if factor.relation in used:
                    continue
                relation = relations.get(factor.relation)
                if relation is None:
                    raise ValueError(
                        f"unknown authored factor relation {factor.relation!r}"
                    )
                if not isinstance(relation, RationalRelationSpec | RelationCascadeSpec):
                    # Shallow specs have unscoped primitive operands.
                    relation = _cascade(
                        factor.relation,
                        declarations,
                        lambda name, _scope: primitive[name],
                    )
                used[factor.relation] = relation
            graphs[declaration.name] = StringFactorGraphSpec(
                variables=tuple(variables),
                relations=tuple(used.items()),
                factors=tuple(
                    (factor.relation, factor.scope) for factor in declaration.factors
                ),
            )
        except (TypeError, ValueError, dx.ValidationError) as error:
            raise QiecDiagnosticError(
                str(error),
                code="qiec-string-graph-declaration",
                file=file_path,
                line=declaration.line,
                column=declaration.col,
            ) from error
    return graphs
