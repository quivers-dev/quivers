"""Check the first-order source scope shared by the exact site interpreters."""

from __future__ import annotations

from collections.abc import Callable
from graphlib import CycleError, TopologicalSorter

from quivers.qiec.builtins import RANDOM
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.differentiation import JvpUnsupported
from quivers.qiec.effects import EMPTY_ROW, EffectRequest, ResumptionGrade, RowEntry
from quivers.qiec.elimination import annotated_type
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    EffectInstanceId,
    HandlerId,
)
from quivers.qiec.module import NamedComputation, QiecModule, validate_module
from quivers.qiec.terms import (
    Bind,
    Call,
    CallAddress,
    Case,
    Computation,
    Handle,
    If,
    Perform,
    Resume,
    Return,
    WithTraceAddresses,
    _CALL_ADDRESS,
)
from quivers.qiec.types import BOOL, REAL, UNIT, TypeApplication, TypeExpr

type _Address = tuple[str, tuple[tuple[str, str | int], ...], tuple[int, ...]]

_AT_MOST_ONE_RESUME = (
    ResumptionGrade.ZERO,
    ResumptionGrade.AFFINE,
    ResumptionGrade.LINEAR,
)


def _random_computation(
    module: QiecModule,
    computation: ComputationId,
    fragment: str,
) -> tuple[KernelRegistry, NamedComputation]:
    """Resolve a validated scalar source with a single nominal Random row.

    Parameters
    ----------
    module : QiecModule
        The source supplying the actual computations and their rows.
    computation : ComputationId
        The selected unspecialized entry.
    fragment : str
        The exact estimator fragment used in refusal diagnostics.
    Returns
    -------
    tuple[KernelRegistry, NamedComputation]
        The validated registry and actual source declaration.

    Raises
    ------
    ValueError
        If there is no computation of the given identity.
    JvpUnsupported
        If the selected entry leaves the fragment.
    """
    registry = validate_module(module)
    owner = next((item for item in module.computations if item.id == computation), None)
    if owner is None:
        raise ValueError(f"unknown computation for {fragment} plan {computation}")
    row = owner.type.effects
    if (
        owner.telescope
        or owner.type.result != REAL
        or any(parameter.type != REAL for parameter in owner.parameters)
        or row.tail is not None
        or len(row.entries) != 1
        or row.entries[0].effect != RANDOM
    ):
        raise JvpUnsupported(
            f"a {fragment} plan needs a scalar real entry with one nominal Random instance"
        )
    return registry, owner


def _check_first_order_graph(
    module: QiecModule,
    owner: NamedComputation,
    fragment: str,
    check_request: Callable[[EffectRequest, EffectInstanceId], None],
    *,
    require_acyclic: bool = False,
    allow_closed_cases: bool = False,
    allow_shot_scopes: bool = False,
    allow_authored_control: bool = False,
    require_at_most_one_resume: bool = False,
    score: RowEntry | None = None,
) -> None:
    """Check the reachable graph of a first-order single-instance entry.

    Parameters
    ----------
    module : QiecModule
        The validated module providing the actual calls.
    owner : NamedComputation
        The selected first-order scalar source with a single nominal effect.
    fragment : str
        The fragment named in refusal diagnostics.
    check_request : Callable
        The fragment's check of an operation on the chosen nominal instance.
    require_acyclic : bool
        Require the reachable source declarations to form an acyclic call graph.
    allow_closed_cases : bool
        Admit monomorphic constructor data with scalar fields and the
        linear call-address scopes of handler discharge.
    allow_shot_scopes : bool
        Admit discharged call and fixed shot address scopes even when
        authored handler control itself is outside the fragment.
    allow_authored_control : bool
        Admit total monomorphic handlers outside the selected effect
        whose clauses introduce no effects, and their discharged shot scopes.
    require_at_most_one_resume : bool
        Limit each admitted authored clause to grade zero, affine or one.
    score : RowEntry or None
        An independently checked outward Score row for the fixed replay.

    Raises
    ------
    JvpUnsupported
        If a reachable declaration, term or operation leaves the fragment.
    """
    row = owner.type.effects
    selected = next(entry for entry in row.entries if entry != score)
    _check_scoped_graph(
        module,
        owner,
        fragment,
        lambda request: check_request(request, selected.instance),
        require_acyclic=require_acyclic,
        allow_closed_cases=allow_closed_cases,
        allow_shot_scopes=allow_shot_scopes,
        allow_authored_control=allow_authored_control,
        require_at_most_one_resume=require_at_most_one_resume,
        allow_subrows=score is not None,
    )


def _check_scoped_graph(
    module: QiecModule,
    owner: NamedComputation,
    fragment: str,
    check_request: Callable[[EffectRequest], None],
    *,
    require_acyclic: bool = False,
    allow_closed_cases: bool = False,
    allow_shot_scopes: bool = False,
    allow_authored_control: bool = False,
    require_at_most_one_resume: bool = False,
    allow_subrows: bool = False,
    lanes: tuple[RowEntry, ...] = (),
) -> None:
    """Check the reachable first-order graph under a bound request rule.

    Parameters
    ----------
    module, owner, fragment, check_request
        The checked graph, selected entry, diagnostic scope and typed
        rule for its outward requests.
    require_acyclic, allow_closed_cases, allow_shot_scopes : bool
        The selected combination of call, finite case and trace conditions.
    allow_authored_control, require_at_most_one_resume : bool
        The corresponding local-handler and resumption-grade conditions.
    allow_subrows : bool
        Admit callees with a subset of the exact outward row.
    lanes : tuple of RowEntry
        The outward deterministic instances checked by their exact identity.

    Raises
    ------
    JvpUnsupported
        If a reachable declaration, term or operation leaves the fragment.
    """
    declarations = {item.id: item for item in module.computations}
    handlers = {item.id: item for item in module.handlers}
    row = owner.type.effects
    observed = {entry.effect for entry in row.entries if entry not in lanes}
    lane_instances = {entry.instance for entry in lanes}
    types: set[TypeExpr] = {REAL, BOOL, UNIT}
    case_constructors: set[ConstructorId] = set()
    if allow_closed_cases:
        scalar_constructors = {
            constructor.id
            for constructor in module.constructors
            if not constructor.telescope
            and all(field.type in types for field in constructor.fields)
        }
        for family in module.families:
            if (
                family.closed
                and not family.parameters
                and not family.indices
                and scalar_constructors.issuperset(family.constructors)
            ):
                types.add(TypeApplication(constructor=family.type_constructor))
                case_constructors.update(family.constructors)
    allow_trace_scopes = allow_closed_cases or allow_shot_scopes
    allow_shot_addresses = allow_authored_control or allow_shot_scopes
    seen = {owner.id}
    seen_handlers: set[HandlerId] = set()
    pending: list[tuple[ComputationId, Computation]] = [(owner.id, owner.body)]
    edges: dict[ComputationId, set[ComputationId]] = {}
    while pending:
        caller, term = pending.pop()
        if isinstance(term, Bind):
            pending.extend(((caller, term.then), (caller, term.first)))
        elif isinstance(term, If):
            pending.extend(((caller, term.otherwise), (caller, term.then)))
        elif allow_closed_cases and isinstance(term, Case):
            if (
                term.motive.indices
                or term.motive.result_type not in types
                or any(
                    branch.static_arguments
                    or branch.constructor not in case_constructors
                    for branch in term.branches
                )
                or (
                    # A default can stand for any constructor of the family.
                    term.otherwise is not None
                    and annotated_type(term.scrutinee) not in types
                )
            ):
                raise JvpUnsupported(
                    f"{fragment} cases need a closed monomorphic family with scalar fields"
                )
            pending.extend((caller, body) for body in term.bodies)
        elif allow_trace_scopes and isinstance(term, WithTraceAddresses):
            if (
                term.previous is not None
                or (term.resumptions and not allow_shot_addresses)
                or term.clauses
                or any(
                    address.local.type != _CALL_ADDRESS for address in term.addresses
                )
            ):
                accepted = (
                    "call and shot addresses"
                    if allow_shot_addresses
                    else "linear call addresses"
                )
                raise JvpUnsupported(f"{fragment} can only restore {accepted}")
            pending.append((caller, term.body))
        elif (
            allow_trace_scopes
            and isinstance(term, CallAddress)
            and term.previous is None
        ):
            continue
        elif isinstance(term, Perform):
            # Module validation closes all other instances at the entry.
            # Those requests run through the checked authored handlers.
            if (
                not allow_authored_control
                or term.request.effect in observed
                or term.request.instance in lane_instances
            ):
                check_request(term.request)
        elif allow_authored_control and isinstance(term, Handle):
            handler = handlers[term.handler]
            if term.instance in lane_instances:
                raise JvpUnsupported(
                    f"{fragment} has an installed handler on its declared outward instance"
                )
            if (
                handler.implementation != "authored"
                or not handler.total
                or handler.effect in observed
                or handler.telescope
                or handler.introduced != EMPTY_ROW
                or handler.input_type not in types
                or handler.output_type not in types
                or any(parameter.type not in types for parameter in handler.parameters)
                or any(
                    parameter.type not in types
                    for clause in handler.clauses
                    for parameter in clause.parameters
                )
            ):
                raise JvpUnsupported(
                    f"{fragment} needs total authored scalar control outside the selected "
                    "effect, with no effects introduced by its clauses"
                )
            if require_at_most_one_resume and any(
                clause.grade not in _AT_MOST_ONE_RESUME for clause in handler.clauses
            ):
                raise JvpUnsupported(
                    f"{fragment} requires at most one resumption per authored clause"
                )
            pending.append((caller, term.computation))
            if handler.id not in seen_handlers:
                seen_handlers.add(handler.id)
                for clause in handler.clauses:
                    assert clause.body is not None
                    pending.append((caller, clause.body))
                if handler.return_clause is not None:
                    pending.append((caller, handler.return_clause.body))
        elif allow_authored_control and isinstance(term, Resume):
            continue
        elif isinstance(term, Call):
            target = declarations[term.callee]
            target_row = target.type.effects
            allowed_row = target_row in (EMPTY_ROW, row) or (
                allow_subrows
                and target_row.tail is None
                and all(entry in row.entries for entry in target_row.entries)
            )
            if (
                target.telescope
                or not allowed_row
                or target.type.result not in types
                or any(parameter.type not in types for parameter in target.parameters)
            ):
                raise JvpUnsupported(f"{fragment} cannot enter call `{term.name}`")
            if require_acyclic:
                edges.setdefault(caller, set()).add(target.id)
            if target.id not in seen:
                seen.add(target.id)
                pending.append((target.id, target.body))
        elif not isinstance(term, Return):
            raise JvpUnsupported(
                f"{type(term).__name__} is outside the {fragment} fragment"
            )
    if require_acyclic:
        try:
            TopologicalSorter(edges).prepare()
        except CycleError as error:
            raise JvpUnsupported(
                f"{fragment} requires an acyclic call graph"
            ) from error
