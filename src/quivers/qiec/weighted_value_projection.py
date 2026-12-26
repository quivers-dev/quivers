"""Share written weighted suffixes for an explicit returned-value observation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal, get_args

from quivers.qiec.builtins import BUILTIN_EFFECTS
from quivers.qiec.discharge import _subterms
from quivers.qiec.effect_law_schema import _module_digest
from quivers.qiec.finite_elimination import (
    _WeightedChain,
    _WeightedClause,
    _WeightedOperations,
    _check_weighted_chain,
    _evaluate_finite,
    _require_pure_factors,
    _weighted_clause,
)
from quivers.qiec.identifiers import ComputationId, SiteId, SourceOrigin
from quivers.qiec.laws import (
    FiniteLawLimit,
    FiniteLawUnsupported,
    FiniteValue,
    _observed,
    _shape,
    _validate_limit,
)
from quivers.qiec.module import NamedComputation, QiecModule, _children, validate_module
from quivers.qiec.state_specialization import _Companion, _LocalNames
from quivers.qiec.terms import (
    Bind,
    Call,
    Computation,
    Handle,
    If,
    LetBinding,
    Local,
    Perform,
    Return,
    Value,
    Var,
)
from quivers.qiec.types import TypeExpr

_COMPUTATIONS = get_args(Computation.__value__)
_VALUES = get_args(Value.__value__)


@dataclass(frozen=True, slots=True)
class WeightedValueRequest:
    """Select an unrolled weighted source entry and an exact observation.

    Parameters
    ----------
    computation : ComputationId
        The original checked entry.
    addition, action : ComputationId
        The named operations actually written in the ordered source clause.
    observation : str
        The requested observation. This projection admits returned values.
    max_syntax_nodes : int
        Limit on retained computation and value syntax, declarations and formals.
    max_occurrences : int
        Limit on the number of continuation occurrences in one complete run.
    """

    computation: ComputationId
    addition: ComputationId
    action: ComputationId
    observation: Literal["returned-value", "addressed-trace"] = "returned-value"
    max_syntax_nodes: int = 65_536
    max_occurrences: int = 65_534


@dataclass(frozen=True, slots=True)
class WeightedValueCost:
    """Measure retained code and the separately unfolded occurrence schedule.

    Parameters
    ----------
    syntax_nodes : int
        Computations, value expressions and bindings, and named declaration
        and formal slots. Types and source paths remain metadata.
    operand_slots : int
        Argument positions of all retained ordinary calls in the projection.
    outer_operands : int
        Generated argument positions forwarding unchanged outer inputs.
    requests, occurrences, leaves : int
        Source weighted requests, their individual resumptions, and terminal
        evaluations on a complete successful run. These counts exclude
        helper internals. Evaluator fuel separately bounds the full run.
    """

    syntax_nodes: int
    operand_slots: int
    outer_operands: int
    requests: int
    occurrences: int
    leaves: int


@dataclass(frozen=True, slots=True)
class WeightedValueProjection:
    """The isolated checked graph of a weighted returned-value projection.

    Parameters
    ----------
    request : WeightedValueRequest
        The independently chosen source entry, operators, and bounds.
    source_digest : str
        The exact checked source digest, before projection.
    executable : QiecModule
        The checked ordinary graph for this returned-value observation.
    request_sites, resume_sites : tuple of SiteId
        The original written sites in order. They identify source syntax.
    cost : WeightedValueCost
        The code and occurrence counts of this projection.
    """

    stage: ClassVar[Literal["weighted-shared-value"]] = "weighted-shared-value"
    request: WeightedValueRequest
    source_digest: str
    executable: QiecModule
    request_sites: tuple[SiteId, ...]
    resume_sites: tuple[SiteId, ...]
    cost: WeightedValueCost

    def run(
        self, arguments: tuple[FiniteValue, ...], *, fuel: int = 65_536
    ) -> FiniteValue:
        """Execute the shared code with every written occurrence retained.

        Parameters
        ----------
        arguments : tuple of FiniteValue
            The checked outer arguments in declaration order.
        fuel : int
            Total ordinary evaluator steps allowed for this invocation.

        Returns
        -------
        FiniteValue
            The exact returned finite value.

        Raises
        ------
        ValueError
            If fuel or the argument count or carrier is invalid.
        FiniteLawLimit
            If the full evaluator reaches its fuel limit.
        """
        _validate_limit("fuel", fuel)
        owner = self.executable.computations[0]
        if len(arguments) != len(owner.parameters):
            raise ValueError("weighted value arguments must match the selected entry")
        point = tuple(
            _observed(_shape(parameter.type), argument)
            for parameter, argument in zip(owner.parameters, arguments, strict=True)
        )
        return _evaluate_finite(
            self.executable, owner.name, point, _shape(owner.type.result), fuel
        )


@dataclass(frozen=True, slots=True)
class _WeightedView:
    """The original selected entry and the data checked for this construction.

    Parameters
    ----------
    owner, helpers
        The checked entry and transitive closure of its ordinary helpers.
    clause, chain
        The actual checked ordered clause and the unrolled schedule.
    state_type
        The exact type threaded by the original initializer and advances.
    weights
        The original formal weight binders of the checked clause.
    sites
        The original direct weighted request sites.
    """

    owner: NamedComputation
    helpers: tuple[NamedComputation, ...]
    clause: _WeightedClause
    chain: _WeightedChain
    state_type: TypeExpr
    weights: tuple[Local, ...]
    sites: tuple[SiteId, ...]


def _select_view(module: QiecModule, request: WeightedValueRequest) -> _WeightedView:
    """Resolve one exact unrolled chain without invoking any weighted path.

    Parameters
    ----------
    module, request
        The checked source and the independently selected names.

    Returns
    -------
    _WeightedView
        The carrier, lexical postlude, and exact ordinary dependency closure.

    Raises
    ------
    FiniteLawUnsupported
        If the selected entry, body, or helper leaves the fragment.
    """
    registry = validate_module(module)
    owners = {item.id: item for item in module.computations}
    owner = owners.get(request.computation)
    if owner is None or not isinstance(scope := owner.body, Handle) or module.gap:
        raise FiniteLawUnsupported(
            "weighted value projection needs a checked source installation"
        )
    handler = registry.handlers[scope.handler]
    if any(item.ref.id == handler.effect.id for item in BUILTIN_EFFECTS):
        raise FiniteLawUnsupported("weighted value projection needs a custom effect")
    initial = scope.computation
    if (
        not isinstance(initial, Bind)
        or not isinstance(initial.first, Call)
        or not isinstance(initial.then, Bind)
    ):
        raise FiniteLawUnsupported(
            "weighted value projection needs an unrolled weighted chain"
        )
    action = owners.get(request.action)
    if request.addition not in owners or action is None or len(action.parameters) != 2:
        raise FiniteLawUnsupported(
            "weighted value projection needs named clause operators"
        )
    weight = action.parameters[0].type
    _shape(weight)
    _shape(owner.type.result)
    operators = _WeightedOperations(
        weight, owner.type.result, request.addition, request.action
    )
    clause = _weighted_clause(
        owner, scope, handler, operators, registry, collect_resume_sites=True
    )
    chain = _check_weighted_chain(owner, scope, clause, operators, owners)
    dependencies = {request.addition, request.action, chain.initial, chain.terminal}
    for weights, advance in chain.layers:
        dependencies.update(weights)
        dependencies.add(advance)
    closure = _require_pure_factors(
        tuple(item for item in owners.values() if item.id in dependencies),
        owners,
        require_acyclic=True,
    )
    helpers = tuple(item for item in owners.values() if item.id in closure)
    if any(
        not isinstance(term, Bind | Call | If | Return)
        for helper in helpers
        for term in _subterms(helper.body)
    ):
        raise FiniteLawUnsupported("weighted value helpers need ordinary finite bodies")
    origins = tuple(
        item.request.origin for item in _subterms(initial) if isinstance(item, Perform)
    )
    sites = tuple(origin.static_site for origin in origins)
    if (
        len(sites) != len(chain.layers)
        or len(set(sites)) != len(sites)
        or any(
            origin.relation != "preserve"
            or origin.parents
            or origin.dynamic_path
            or origin.resumption_path
            for origin in origins
        )
    ):
        raise FiniteLawUnsupported(
            "weighted value projection needs distinct written request sites"
        )
    return _WeightedView(
        owner,
        helpers,
        clause,
        chain,
        initial.binder.type,
        handler.clauses[0].parameters,
        sites,
    )


def _measure(root: object) -> tuple[int, int]:
    """Count syntax occurrences and call operand slots in a checked subtree.

    Parameters
    ----------
    root : object
        The term or declaration to measure structurally.

    Returns
    -------
    tuple of int
        Its syntax nodes and ordered argument slots.
    """
    pending = [root]
    syntax = arguments = 0
    while pending:
        node = pending.pop()
        if isinstance(node, NamedComputation):
            syntax += 1 + len(node.parameters)
            pending.append(node.body)
        elif isinstance(node, _COMPUTATIONS + _VALUES + (LetBinding,)):
            syntax += 1
            if isinstance(node, Call):
                arguments += len(node.arguments)
            pending.extend(_children(node))
        elif isinstance(node, tuple):
            pending.extend(node)
    return syntax, arguments


def _check_cost(
    view: _WeightedView, request: WeightedValueRequest
) -> WeightedValueCost:
    """Bound retained syntax and complete occurrences before graph construction.

    Parameters
    ----------
    view, request
        The checked source layout and independent bounds.

    Returns
    -------
    WeightedValueCost
        The exact structural and complete-occurrence counts.

    Raises
    ------
    FiniteLawLimit
        If either independent bound is exceeded.
    """
    depth = len(view.chain.layers)
    arity = len(view.clause.responses)
    k = len(view.owner.parameters)
    leaves, occurrences = 1, 0
    for _ in view.chain.layers:
        if leaves > (request.max_occurrences - occurrences) // arity:
            raise FiniteLawLimit(
                f"weighted value projection exceeds {request.max_occurrences} continuation occurrences"
            )
        leaves *= arity
        occurrences += leaves

    helper_nodes, helper_args = map(sum, zip(*map(_measure, view.helpers), strict=True))
    postlude_nodes, postlude_args = _measure(view.clause.postlude)
    literals = sum(_measure(term)[0] for term, _ in view.clause.responses)
    # A layer has four binds per occurrence, three calls and a literal
    # return per occurrence, and the final shared combiner call.
    layer_args = arity * (3 * k + 7)
    layer_nodes = k + 2 + 8 * arity + 1 + literals + layer_args
    root_nodes = 1 + k + 3 + (2 * k + 1)
    terminal_nodes = (k + 2) + 1 + (k + 1)
    combiner_nodes = 1 + 2 * arity + postlude_nodes
    syntax = (
        helper_nodes
        + root_nodes
        + terminal_nodes
        + combiner_nodes
        + depth * layer_nodes
    )
    if syntax > request.max_syntax_nodes:
        raise FiniteLawLimit(
            f"weighted value projection needs {syntax} syntax nodes, exceeding {request.max_syntax_nodes}"
        )
    return WeightedValueCost(
        syntax,
        helper_args + postlude_args + 3 * k + 2 + depth * layer_args,
        k * (3 * depth * arity + 3),
        1 + occurrences - leaves,
        occurrences,
        leaves,
    )


def _materialize(module: QiecModule, view: _WeightedView) -> QiecModule:
    """Build one reusable ordered combiner and one definition per suffix.

    Parameters
    ----------
    module, view
        The original module and checked weighted layout.

    Returns
    -------
    QiecModule
        The isolated ordinary graph rooted at the selected entry.

    Raises
    ------
    FiniteLawUnsupported
        If a generated definition would conflict with an original identity.
    """
    owner = view.owner
    names = _LocalNames(owner)
    used_ids = {item.id for item in module.computations}
    used_names = {item.name for item in module.computations}
    answer = owner.type.result

    def new(role: str, index: int) -> _Companion:
        """Reserve a nominal definition with a deterministic source identity.

        Parameters
        ----------
        role, index
            The generated declaration's role and layer.

        Returns
        -------
        _Companion
            Its reserved checked signature.

        Raises
        ------
        FiniteLawUnsupported
            If the generated identity or name is already in the source.
        """
        identity = ComputationId.derive("weighted-value-v1", owner.id, role, index)
        name = f"__weighted_value_{identity.digest}"
        if identity in used_ids or name in used_names:
            raise FiniteLawUnsupported(
                "weighted value projection has a companion identity conflict"
            )
        used_ids.add(identity)
        used_names.add(name)
        return _Companion(identity, name, answer)

    def origin(role: str, index: int, shot: int = 0) -> SourceOrigin:
        """Keep short generated paths under the checked source owner.

        Parameters
        ----------
        role, index, shot
            The lexical role, written layer, and optional occurrence index.

        Returns
        -------
        SourceOrigin
            The generated location in the original source module.
        """
        return owner.origin.with_(
            structural_path=(
                *owner.origin.structural_path,
                "weighted-value",
                role,
                index,
                shot,
            )
        )

    original = {
        item.id: _Companion(item.id, item.name, item.type.result)
        for item in view.helpers
    }
    combine = new("combine", 0)
    depth = len(view.chain.layers)
    suffixes = tuple(new("suffix", i) for i in range(depth + 1))
    captures = tuple(Var(local=parameter) for parameter in owner.parameters)
    init = names.fresh(view.state_type)
    root = Bind(
        binder=init,
        first=original[view.chain.initial].call(captures, origin("initial", 0)),
        then=suffixes[0].call((*captures, Var(local=init)), origin("suffix", 0)),
    )
    definitions = [
        owner.with_(body=root),
        *view.helpers,
        combine.declaration(
            (*view.weights, *view.clause.answer_binders),
            view.clause.postlude,
            origin("combine", 0),
        ),
    ]
    for i, (weights, advance) in enumerate(view.chain.layers):
        state = names.fresh(view.state_type)
        current = (*captures, Var(local=state))
        bindings: list[tuple[Local, Computation]] = []
        weight_values: list[Value] = []
        response_values: list[Value] = []
        answers: list[Value] = []
        for j, (weight, (literal, _)) in enumerate(
            zip(weights, view.clause.responses, strict=True)
        ):
            response = names.fresh(view.clause.response_type)
            value = Var(local=response)
            coefficient = names.fresh(original[weight].result)
            bindings.extend(
                (
                    (response, Return(value=literal)),
                    (
                        coefficient,
                        original[weight].call(
                            (*current, value), origin("weight", i, j)
                        ),
                    ),
                )
            )
            response_values.append(value)
            weight_values.append(Var(local=coefficient))
        for j, response_value in enumerate(response_values):
            updated = names.fresh(view.state_type)
            branch_answer = names.fresh(answer)
            bindings.extend(
                (
                    (
                        updated,
                        original[advance].call(
                            (*current, response_value), origin("advance", i, j)
                        ),
                    ),
                    (
                        branch_answer,
                        suffixes[i + 1].call(
                            (*captures, Var(local=updated)), origin("resume", i, j)
                        ),
                    ),
                )
            )
            answers.append(Var(local=branch_answer))
        body: Computation = combine.call(
            (*weight_values, *answers), origin("combine", i)
        )
        for binder, first in reversed(bindings):
            body = Bind(binder=binder, first=first, then=body)
        definitions.append(
            suffixes[i].declaration(
                (*owner.parameters, state), body, origin("suffix", i)
            )
        )
    final_state = names.fresh(view.state_type)
    definitions.append(
        suffixes[-1].declaration(
            (*owner.parameters, final_state),
            original[view.chain.terminal].call(
                (*captures, Var(local=final_state)), origin("terminal", depth)
            ),
            origin("suffix", depth),
        )
    )
    executable = module.with_(
        computations=tuple(definitions),
        entries=(),
        handlers=(),
        abstract=module.abstract_among(definitions),
    )
    validate_module(executable)
    return executable


def _select_weighted_value(
    module: QiecModule, request: WeightedValueRequest
) -> WeightedValueProjection:
    """Select the source-bound returned-value graph.

    Parameters
    ----------
    module, request
        The original checked graph and independent request.

    Returns
    -------
    WeightedValueProjection
        The checked executable and its structural evidence.

    Raises
    ------
    FiniteLawUnsupported
        If the requested observation or checked source is unsupported.
    FiniteLawLimit
        If the retained syntax or complete occurrence count is too large.
    RuntimeError
        If materialization violates the preflight accounting.
    """
    if request.observation != "returned-value":
        raise FiniteLawUnsupported(
            "weighted value projection preserves only the returned value"
        )
    _validate_limit("max_syntax_nodes", request.max_syntax_nodes)
    _validate_limit("max_occurrences", request.max_occurrences)
    view = _select_view(module, request)
    cost = _check_cost(view, request)
    executable = _materialize(module, view)
    if _measure(executable.computations) != (cost.syntax_nodes, cost.operand_slots):
        raise RuntimeError(
            "weighted value projection disagrees with checked syntax accounting"
        )
    return WeightedValueProjection(
        request,
        _module_digest(module),
        executable,
        view.sites,
        view.clause.resume_sites,
        cost,
    )


__all__ = ["WeightedValueCost", "WeightedValueProjection", "WeightedValueRequest"]
