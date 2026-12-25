"""The expansion of a case's default into a branch for each constructor.

A case may state one body for every constructor its branches do not name
([`Case`][quivers.qiec.terms.Case]). A consumer whose own case has a branch
for each constructor reads the expansion instead. The expansion has the type
and the row of the case it expands and runs the same body for every value,
since the default is typed at the scrutinee's own indices and reads nothing
of the constructor.
"""

from __future__ import annotations

from quivers.qiec.checking import KernelRegistry
from quivers.qiec.coverage import constructor_skolems
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.elimination import (
    _skolem_identity,
    annotated_type,
    nodes,
    rewrite,
)
from quivers.qiec.identifiers import StaticScopeId
from quivers.qiec.invariants import InternalInvariantError
from quivers.qiec.module import QiecModule, declaration_registry
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_telescope,
    substitute_computation,
    substitute_type,
)
from quivers.qiec.terms import Case, CaseBranch, Computation, Local
from quivers.qiec.types import TypeApplication


def _copied(
    body: Computation, registry: KernelRegistry, owner: StaticScopeId
) -> Computation:
    """Copy a computation under static scopes of its own.

    Parameters
    ----------
    body : Computation
        The computation.
    registry : KernelRegistry
        The declarations of the families it analyzes.
    owner : StaticScopeId
        What the new scopes derive from, one for each copy.

    Returns
    -------
    Computation
        The computation with a new scope for each branch in it, and with the
        static variables each branch binds renamed to those of its new scope.
    """

    def rule(_original: object, node: object) -> object:
        """Renew the scope of a branch.

        Parameters
        ----------
        _original : object
            The node before.
        node : object
            The node over its rewritten children.

        Returns
        -------
        object
            The branch under its new scope, or the node.
        """
        if not isinstance(node, CaseBranch):
            return node
        scope = StaticScopeId.derive(owner, node.scope)
        if not node.static_arguments:
            return node.with_(scope=scope)
        skolems = constructor_skolems(registry.constructor(node.constructor), scope)
        renamed = StaticSubstitution(
            rigid=tuple(
                (_skolem_identity(argument), skolem)
                for argument, skolem in zip(node.static_arguments, skolems, strict=True)
            )
        )
        return node.with_(
            scope=scope,
            static_arguments=skolems,
            fields=tuple(
                field.with_(type=substitute_type(field.type, renamed))
                for field in node.fields
            ),
            body=substitute_computation(node.body, renamed),
        )

    return rewrite(body, rule)


def expanded_cases(
    body: Computation, registry: KernelRegistry, owner: StaticScopeId
) -> Computation:
    """Write every default of a computation as explicit branches.

    Parameters
    ----------
    body : Computation
        A checked computation.
    registry : KernelRegistry
        The declarations of the families it analyzes.
    owner : StaticScopeId
        What the scopes of the new branches derive from, one for each
        computation expanded.

    Returns
    -------
    Computation
        The computation with no default in it. The branches of an expanded
        case are in the order the family declares its constructors. The new
        ones hold the default, or a copy of it under static scopes of its own
        when it analyzes a case, since no two branches may share a scope.

    Raises
    ------
    InternalInvariantError
        If the scrutinee of a case with a default has no family type,
        which no checked case has.
    """
    taken = {node.name for node in nodes(body) if isinstance(node, Local)}
    count = 0

    def fresh() -> str:
        """A local name the computation does not use.

        Returns
        -------
        str
            The name.
        """
        nonlocal count
        while True:
            count += 1
            name = f"unread_{count}"
            if name not in taken:
                return name

    def unnamed(
        otherwise: Computation,
        constructor: ConstructorDecl,
        parameters: StaticSubstitution,
        position: int,
    ) -> CaseBranch:
        """The branch that runs the default for one constructor.

        Parameters
        ----------
        otherwise : Computation
            The default.
        constructor : ConstructorDecl
            The constructor.
        parameters : StaticSubstitution
            The family's parameters at the scrutinee.
        position : int
            The case's position among those expanded.

        Returns
        -------
        CaseBranch
            The branch, under a scope and field names of its own.
        """
        scope = StaticScopeId.derive(owner, "default", position, constructor.id)
        skolems = constructor_skolems(constructor, scope)
        own = instantiate_telescope(constructor.telescope, skolems)
        substitution = StaticSubstitution(
            types=(*parameters.types, *own.types),
            indices=(*parameters.indices, *own.indices),
            effects=(*parameters.effects, *own.effects),
        )
        return CaseBranch(
            constructor=constructor.id,
            static_arguments=skolems,
            fields=tuple(
                Local(name=fresh(), type=substitute_type(field.type, substitution))
                for field in constructor.fields
            ),
            body=_copied(otherwise, registry, scope),
            scope=scope,
        )

    expanded = 0

    def family_of(case: Case) -> tuple[FamilyDecl, TypeApplication]:
        """The family a case analyzes, at its scrutinee's arguments.

        Parameters
        ----------
        case : Case
            The case.

        Returns
        -------
        tuple[FamilyDecl, TypeApplication]
            The declaration and the scrutinee's type.

        Raises
        ------
        InternalInvariantError
            If the scrutinee states no family type.
        """
        type_ = annotated_type(case.scrutinee)
        if not isinstance(type_, TypeApplication):
            raise InternalInvariantError(
                f"the scrutinee of a checked case has type {type_!r}, of no family"
            )
        return registry.family_for_type(type_), type_

    def rule(_original: object, node: object) -> object:
        """Expand a case that has a default.

        Parameters
        ----------
        _original : object
            The node before.
        node : object
            The node over its rewritten children.

        Returns
        -------
        object
            The expanded case, or the node.
        """
        nonlocal expanded
        if not isinstance(node, Case) or node.otherwise is None:
            return node
        expanded += 1
        family, type_ = family_of(node)
        parameters = instantiate_telescope(
            family.parameters, type_.arguments[: len(family.parameters)]
        )
        branches = tuple(
            node.branch(identity)
            or unnamed(
                node.otherwise,
                registry.constructor(identity),
                parameters,
                expanded,
            )
            for identity in family.constructors
        )
        return node.with_(branches=branches, otherwise=None)

    return rewrite(body, rule)


def expanded_module(module: QiecModule) -> QiecModule:
    """Write every default of a module's computations as explicit branches.

    Parameters
    ----------
    module : QiecModule
        A checked module.

    Returns
    -------
    QiecModule
        The module with no default in a computation or a handler clause, or
        the module itself when it has none.

    Raises
    ------
    InternalInvariantError
        If the scrutinee of a case with a default has no family type,
        which no checked case has.
    """
    parts = (module.computations, module.handlers)
    if not any(
        isinstance(node, Case) and node.otherwise is not None for node in nodes(parts)
    ):
        return module
    registry = declaration_registry(module)
    return module.with_(
        computations=tuple(
            computation.with_(
                body=expanded_cases(
                    computation.body,
                    registry,
                    StaticScopeId.derive(module.module, computation.id),
                )
            )
            for computation in module.computations
        ),
        handlers=tuple(
            handler.with_(
                clauses=tuple(
                    clause
                    if clause.body is None
                    else clause.with_(
                        body=expanded_cases(
                            clause.body,
                            registry,
                            StaticScopeId.derive(
                                module.module, handler.id, clause.operation
                            ),
                        )
                    )
                    for clause in handler.clauses
                ),
                return_clause=None
                if handler.return_clause is None
                else handler.return_clause.with_(
                    body=expanded_cases(
                        handler.return_clause.body,
                        registry,
                        StaticScopeId.derive(module.module, handler.id, "return"),
                    )
                ),
            )
            for handler in module.handlers
        ),
    )


__all__: list[str] = []
