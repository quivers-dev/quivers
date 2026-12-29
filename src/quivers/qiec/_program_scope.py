"""The part of a checked module its programs reach.

A flat module holds every computation of every module it imports, among them
the fixtures of an imported module's tests. A reader that translates a
program needs only what the program reaches: a computation outside that may
have no translation, or one that is large, and neither concerns the program.
"""

from __future__ import annotations

from collections.abc import Mapping, Set

from quivers.qiec.foreign import (
    DeductionChart,
    DeductionOutcomes,
    DeductionProofs,
    DeductionWitness,
)
from quivers.qiec.identifiers import StableId
from quivers.qiec.module import (
    QiecModule,
    called_computations,
    installed_handlers,
    named_laws,
)
from quivers.qiec.rules import RulePresentation
from quivers.qiec.terms import Computation


def core_dependencies(module: QiecModule) -> dict[StableId, set[StableId]]:
    """What each computation and handler of a module reaches directly.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    dict[StableId, set[StableId]]
        By the identity of each computation and handler, the computations
        its bodies call and the handlers they install, with the side
        conditions, the weights and the slot normalizers of the rules a
        deduction's handler searches.
    """

    def references(body: Computation) -> set[StableId]:
        """What one body calls and installs.

        Parameters
        ----------
        body : Computation
            The body.

        Returns
        -------
        set[StableId]
            The identities of its callees and of its handlers.
        """
        return {*called_computations(body), *installed_handlers(body)}

    graph: dict[StableId, set[StableId]] = {
        item.id: references(item.body) for item in module.computations
    }
    for handler in module.handlers:
        dependencies = {
            identity
            for clause in (*handler.clauses, handler.return_clause)
            if clause is not None and clause.body is not None
            for identity in references(clause.body)
        }
        foreign = handler.foreign
        if isinstance(foreign, DeductionProofs):
            foreign = foreign.chart
        if isinstance(foreign, DeductionChart):
            dependencies.update(foreign.weight_computations)
        if isinstance(
            foreign, DeductionOutcomes | DeductionWitness | DeductionChart
        ) and isinstance(foreign.presentation, RulePresentation):
            dependencies.update(guard.id for guard in foreign.presentation.conditions)
            dependencies.update(
                normalizer
                for _, normalizer in foreign.presentation.normal_forms.normalizers
            )
        graph[handler.id] = dependencies
    return graph


def dependency_closure[T](graph: Mapping[T, Set[T]], roots: Set[T]) -> frozenset[T]:
    """Close a set of declarations over a dependency graph.

    Parameters
    ----------
    graph : Mapping[T, Set[T]]
        What each declaration reaches directly.
    roots : Set[T]
        The declarations to start from.

    Returns
    -------
    frozenset[T]
        The roots and everything they reach, transitively.
    """
    found: set[T] = set()
    pending = list(roots)
    while pending:
        identity = pending.pop()
        if identity in found:
            continue
        found.add(identity)
        pending.extend(graph.get(identity, ()))
    return frozenset(found)


def declared_member_ids(module: QiecModule) -> set[StableId]:
    """The computations that distribution and bijector declarations name.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    set[StableId]
        The computation of every member of every declaration.
    """
    return {
        member.computation
        for declaration in (*module.declared_families, *module.declared_bijectors)
        for member in declaration.members
    }


def omit_declarations(module: QiecModule, omitted: Set[StableId]) -> QiecModule:
    """A module without some of its computations and handlers.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    omitted : Set[StableId]
        The identities to leave out; nothing that stays may reach one.

    Returns
    -------
    QiecModule
        The module without them, and without the entries of omitted
        programs.
    """
    computations = tuple(item for item in module.computations if item.id not in omitted)
    return module.with_(
        entries=tuple(
            entry for entry in module.entries if entry.computation not in omitted
        ),
        computations=computations,
        abstract=module.abstract_among(computations),
        handlers=tuple(item for item in module.handlers if item.id not in omitted),
    )


def program_scope(module: QiecModule, *programs: str) -> QiecModule:
    """A module with only what some of its programs reach.

    A law a program constructs reaches the members of its declaration, so a
    declared distribution or bijector stays when the program draws from it
    and is left out with its members when nothing kept constructs it.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    *programs : str
        The programs' names.

    Returns
    -------
    QiecModule
        The module with the programs and every computation, handler and
        declared law they reach, among them the helpers their elaboration
        made, such as a marginalized block's body. The module itself when
        that is all of it.

    Raises
    ------
    ValueError
        If the module has no program of a name.
    """
    entries: dict[str, StableId] = {
        item.name: item.computation for item in module.entries
    }
    for program in programs:
        if program not in entries:
            raise ValueError(f"module {module.module!r} has no program {program!r}")
    roots = {entries[program] for program in programs}
    laws = {
        item.name: {member.computation for member in item.members}
        for item in (*module.declared_families, *module.declared_bijectors)
    }
    graph = core_dependencies(module)
    bodies = [
        *((item.id, item.body) for item in module.computations),
        *(
            (handler.id, clause.body)
            for handler in module.handlers
            for clause in (*handler.clauses, handler.return_clause)
            if clause is not None and clause.body is not None
        ),
    ]
    for owner, body in bodies:
        for name in named_laws(body) & laws.keys():
            graph[owner] |= laws[name]
    kept = dependency_closure(graph, roots)
    omitted = graph.keys() - kept
    if not omitted:
        return module
    return omit_declarations(module, omitted).with_(
        declared_families=tuple(
            item for item in module.declared_families if laws[item.name] <= kept
        ),
        declared_bijectors=tuple(
            item for item in module.declared_bijectors if laws[item.name] <= kept
        ),
    )
