"""Check a normalized completion of a finite addressed Bernoulli branch."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import cast

from quivers.qiec._random_site_graph import _Address, _random_computation
from quivers.qiec.bernoulli_estimators import _check_request
from quivers.qiec.contracts import SiteEstimator
from quivers.qiec.differentiation import ExactJvp, JvpUnsupported, _bound, _fraction
from quivers.qiec.finite_marginalization import (
    _History,
    _checked_finite_unit,
    _prior_histories,
)
from quivers.qiec.identifiers import ComputationId, EffectInstanceId, SiteId
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.scoped_catch import _fresh_local
from quivers.qiec.terms import (
    Bind,
    Computation,
    DistributionValue,
    If,
    LiteralValue,
    Perform,
    Return,
    SiteValue,
    Var,
)
from quivers.qiec.types import BOOL, REAL


@dataclass(frozen=True, slots=True)
class BernoulliCompletionAtom:
    """One chronological history of a checked source or completed law.

    Parameters
    ----------
    history : tuple
        The full request addresses and their Boolean outcomes.
    mass, result : ExactJvp
        The exact joint atom mass, returned scalar and their directional
        derivatives at the report's parameter point.
    """

    history: _History
    mass: ExactJvp
    result: ExactJvp


@dataclass(frozen=True, slots=True)
class BernoulliCompletion:
    """A source-bound finite completion and its addressed projection.

    Parameters
    ----------
    computation : ComputationId
        The named source entry retained by the ordinary QIEC completion.
    point, direction : tuple of Fraction
        The exact parameter point and direction recorded by the check.
    completed_module : QiecModule
        The checked graph that executes one additional inactive draw.
    selector : tuple
        The full address common to the two original branches.
    auxiliaries : tuple
        The true-arm and false-arm canonical addresses with their fixed
        probabilities when inactive, in that order.
    source, extended, projected : tuple of BernoulliCompletionAtom
        The four original atoms, eight completed atoms, and four atoms
        obtained by summing over the removed coordinate. Chronological
        histories in the completed law record all three actual draws.
    source_steps, completed_steps : int
        Machine steps measured across the respective bounded replay trees.
    """

    computation: ComputationId
    point: tuple[Fraction, ...]
    direction: tuple[Fraction, ...]
    completed_module: QiecModule
    selector: _Address
    auxiliaries: tuple[tuple[_Address, Fraction], ...]
    source: tuple[BernoulliCompletionAtom, ...]
    extended: tuple[BernoulliCompletionAtom, ...]
    projected: tuple[BernoulliCompletionAtom, ...]
    source_steps: int
    completed_steps: int


def _arm(term: Computation, instance: EffectInstanceId) -> tuple[Bind, Perform]:
    """Check that a selected arm contains one direct sample and one return.

    Parameters
    ----------
    term : Computation
        The actual checked source arm.
    instance : EffectInstanceId
        The unique nominal Random instance of the entry.

    Returns
    -------
    tuple of Bind and Perform
        The unmodified arm and its active request.

    Raises
    ------
    JvpUnsupported
        If the arm performs different control or cannot be completed.
    """
    if not (
        isinstance(term, Bind)
        and isinstance(term.first, Perform)
        and isinstance(term.then, Return)
    ):
        raise JvpUnsupported("Bernoulli completion needs exactly one draw in each arm")
    _check_request(term.first.request, instance)
    return term, term.first


def _extend_arm(
    active: Bind, inactive: Perform, probability: Fraction, used: set[str]
) -> Bind:
    """Append the inactive coordinate after saving the original result.

    Parameters
    ----------
    active : Bind
        The unchanged selected arm.
    inactive : Perform
        The other arm's exact request with its canonical coordinate.
    probability : Fraction
        The exactly representable, fixed auxiliary probability.
    used : set of str
        The enclosing local names, extended by the fresh internal names.

    Returns
    -------
    Bind
        One original arm followed by a draw at the inactive coordinate.
    """
    site, distribution = inactive.request.arguments
    assert isinstance(distribution, DistributionValue)
    auxiliary = distribution.with_(
        arguments=(("probs", LiteralValue(type=REAL, value=float(probability))),),
    )
    request = inactive.request.with_(arguments=(site, auxiliary))
    saved = _fresh_local("completed_result", REAL, used)
    unused = _fresh_local("completed_inactive", BOOL, used)
    return Bind(
        first=active,
        binder=saved,
        then=Bind(
            first=inactive.with_(request=request),
            binder=unused,
            then=Return(value=Var(local=saved)),
        ),
    )


def _project_completion(
    source: tuple[BernoulliCompletionAtom, ...],
    extended: tuple[BernoulliCompletionAtom, ...],
    selector: _Address,
    left: tuple[_Address, Fraction],
    right: tuple[_Address, Fraction],
) -> tuple[BernoulliCompletionAtom, ...]:
    """Sum both inactive atoms at each unchanged chronological source key.

    Parameters
    ----------
    source, extended : tuple of BernoulliCompletionAtom
        The original and completed laws from the ordinary evaluator.
    selector : tuple
        The selector's original address.
    left, right : tuple
        The true and false arm addresses and their inactive probabilities.

    Returns
    -------
    tuple of BernoulliCompletionAtom
        The exact projection of the extended law to the source histories.

    Raises
    ------
    JvpUnsupported
        If the extended law changes a retained address, result or mass.
    """
    completed_atoms = {atom.history: atom for atom in extended}
    projected: list[BernoulliCompletionAtom] = []
    for atom in source:
        if len(atom.history) != 2 or atom.history[0][0] != selector:
            raise JvpUnsupported(
                "Bernoulli completion lost its original selector address"
            )
        first = atom.history[0][1]
        active, inactive = (left, right) if first else (right, left)
        if atom.history[1][0] != active[0]:
            raise JvpUnsupported("Bernoulli completion lost its selected arm address")
        address, probability = inactive
        weight = tangent = Fraction(0)
        for bit, factor in ((False, 1 - probability), (True, probability)):
            extended_atom = completed_atoms.pop((*atom.history, (address, bit)), None)
            expected = ExactJvp(atom.mass.value * factor, atom.mass.tangent * factor)
            if (
                extended_atom is None
                or extended_atom.mass != expected
                or extended_atom.result != atom.result
            ):
                raise JvpUnsupported(
                    "Bernoulli completion failed the addressed product law"
                )
            weight += extended_atom.mass.value
            tangent += extended_atom.mass.tangent
        _bound(weight, tangent)
        marginal = BernoulliCompletionAtom(
            atom.history, ExactJvp(weight, tangent), atom.result
        )
        if marginal != atom:
            raise JvpUnsupported(
                "Bernoulli completion changed the original projected mass"
            )
        projected.append(marginal)
    if len(source) != 4 or len(extended) != 8 or completed_atoms:
        raise JvpUnsupported("Bernoulli completion has an unexpected addressed support")
    return tuple(projected)


@dataclass(frozen=True, slots=True)
class _CompletionShape:
    """The checked source and its three original Bernoulli sites.

    Parameters
    ----------
    owner : NamedComputation
        The computation that lexically owns the original requests.
    root, selector, branch : Bind, Perform, If
        The source binder, its selector draw, and the conditional it controls.
    left, right : tuple
        Each unchanged arm paired with its direct Bernoulli draw.
    sites, labels : tuple
        Original static identities and literal labels in selector, left,
        right order.
    """

    owner: NamedComputation
    root: Bind
    selector: Perform
    branch: If
    left: tuple[Bind, Perform]
    right: tuple[Bind, Perform]
    sites: tuple[SiteId, SiteId, SiteId]
    labels: tuple[str, str, str]


def _completion_shape(
    module: QiecModule, computation: ComputationId
) -> _CompletionShape:
    """Recognize the original selector and two direct Bernoulli arms.

    Parameters
    ----------
    module : QiecModule
        The checked source that owns the selected computation.
    computation : ComputationId
        The named branch to check.

    Returns
    -------
    _CompletionShape
        The branches, their requests and their original identities.

    Raises
    ------
    ValueError
        If the named computation does not exist.
    JvpUnsupported
        If the control, effects or site provenance leave the admitted fragment.
    """
    _, owner = _random_computation(module, computation, "Bernoulli completion")
    instance = owner.type.effects.entries[0].instance
    root = owner.body
    if not (
        isinstance(root, Bind)
        and isinstance(root.first, Perform)
        and isinstance(root.then, If)
        and isinstance(root.then.condition, Var)
        and root.then.condition.local == root.binder
    ):
        raise JvpUnsupported(
            "Bernoulli completion needs a direct draw and its selector"
        )
    _check_request(root.first.request, instance)
    branch = root.then
    yes, left = _arm(branch.then, instance)
    no, right = _arm(branch.otherwise, instance)
    requests = (root.first.request, left.request, right.request)
    origins = tuple(request.origin for request in requests)
    if any(
        origin.dynamic_path
        or origin.resumption_path
        or origin.parents
        or origin.relation != "preserve"
        for origin in origins
    ):
        raise JvpUnsupported("Bernoulli completion needs original request provenance")
    sites = (origins[0].static_site, origins[1].static_site, origins[2].static_site)
    selector_label, left_label, right_label = (
        cast(SiteValue, request.arguments[0]).label for request in requests
    )
    labels = (selector_label, left_label, right_label)
    if len(set(sites)) != 3 or len(set(labels)) != 3 or not all(labels):
        raise JvpUnsupported("Bernoulli completion needs three distinct named sites")

    return _CompletionShape(
        owner, root, root.first, branch, (yes, left), (no, right), sites, labels
    )


def _completion_probabilities(
    sites: tuple[SiteId, SiteId],
    auxiliaries: tuple[tuple[SiteId, int | Fraction], ...],
) -> tuple[Fraction, Fraction]:
    """Resolve fixed normalized auxiliary laws in true-arm, false-arm order.

    Parameters
    ----------
    sites : tuple of SiteId
        The exact original arm sites.
    auxiliaries : tuple
        The original sites and proposed exact probabilities.

    Returns
    -------
    tuple of Fraction
        The exact Real probabilities in arm order.

    Raises
    ------
    ValueError
        If a site is missing, repeated or unknown, or its probability invalid.
    """
    fixed = {site: _fraction(probability) for site, probability in auxiliaries}
    if len(auxiliaries) != 2 or set(fixed) != set(sites):
        raise ValueError("declare one auxiliary probability for each actual arm site")
    for probability in fixed.values():
        if not 0 < probability < 1 or Fraction(float(probability)) != probability:
            raise ValueError(
                "auxiliary probability must be an exact interior Real literal"
            )
    return fixed[sites[0]], fixed[sites[1]]


def _named_completion_auxiliaries(
    module: QiecModule,
    computation: ComputationId,
    auxiliaries: tuple[tuple[str, float], ...],
) -> tuple[tuple[SiteId, Fraction], ...]:
    """Bind parsed Real constants to the actual arm sites of one source owner.

    Parameters
    ----------
    module : QiecModule
        The checked original executable graph.
    computation : ComputationId
        The exact computation in which the two labels must occur.
    auxiliaries : tuple
        Original arm site labels and parsed binary64 Real constants.

    Returns
    -------
    tuple
        Original arm site identities paired with their exact probabilities.

    Raises
    ------
    ValueError
        If an auxiliary cannot bind or its probability is outside the interior.
    JvpUnsupported
        If the selected source leaves the checked completion fragment.
    """
    shape = _completion_shape(module, computation)
    sites = shape.sites[1:]
    by_label = dict(zip(shape.labels[1:], sites, strict=True))
    if len(auxiliaries) != 2 or {label for label, _ in auxiliaries} != set(by_label):
        raise ValueError("declare one auxiliary probability for each actual arm site")
    if any(not 0 < value < 1 for _, value in auxiliaries):
        raise ValueError("auxiliary probability must be an exact interior Real literal")
    resolved = tuple((by_label[label], Fraction(value)) for label, value in auxiliaries)
    probabilities = _completion_probabilities(sites, resolved)
    return tuple(zip(sites, probabilities, strict=True))


def plan_bernoulli_completion(
    module: QiecModule,
    computation: ComputationId,
    arguments: tuple[int | Fraction, ...],
    direction: tuple[int | Fraction, ...],
    auxiliaries: tuple[tuple[SiteId, Fraction], ...],
    *,
    completed_module: QiecModule | None = None,
    fuel: int = 65_536,
) -> BernoulliCompletion:
    """Check a fixed normalized completion on an authored Bernoulli branch.

    The source has a direct Boolean selector draw and one differently
    named Bernoulli draw and scalar return in each arm. The completed
    graph saves that exact arm's result before drawing the other arm's
    coordinate. Each auxiliary is a fixed scalar probability exactly
    representable by a Real literal. The original and extended laws have
    different histories. Dropping the inactive coordinate preserves the
    joint mass and its directional derivative without rescaling.

    Parameters
    ----------
    module : QiecModule
        The independently checked original module.
    computation : ComputationId
        The actual source entry to complete.
    arguments, direction : tuple of int or Fraction
        The exact parameter point and direction for both addressed laws.
    auxiliaries : tuple
        One pair of original static site identity and fixed exact
        interior probability for each arm. Input order is immaterial.
    completed_module : QiecModule or None
        An independently provided completed graph to verify. When absent,
        construct the canonical ordinary QIEC graph from the source.
    fuel : int
        Evaluator step bound for each replay of either graph.

    Returns
    -------
    BernoulliCompletion
        The addressed source, extension and projection verified at the
        requested point and direction.

    Raises
    ------
    JvpUnsupported
        If the source shape, nominal addresses, candidate completion or
        regularity lies outside the checked fragment.
    JvpLimit
        If an exact computation exceeds its replay or number bound.
    ValueError
        If an auxiliary declaration or replay input is invalid.
    """
    shape = _completion_shape(module, computation)
    owner, root, branch = shape.owner, shape.root, shape.branch
    yes, left = shape.left
    no, right = shape.right
    sites = shape.sites
    left_probability, right_probability = _completion_probabilities(
        sites[1:], auxiliaries
    )
    used = {parameter.name for parameter in owner.parameters} | {root.binder.name}
    completed = owner.with_(
        body=root.with_(
            then=branch.with_(
                then=_extend_arm(yes, right, right_probability, used),
                otherwise=_extend_arm(no, left, left_probability, used),
            )
        ),
    )
    expected_module = module.with_(
        computations=tuple(
            completed if item.id == computation else item
            for item in module.computations
        ),
    )
    if completed_module is not None and completed_module != expected_module:
        raise JvpUnsupported(
            "Bernoulli completion differs from the selected source or declared auxiliary laws"
        )
    selected = expected_module if completed_module is None else completed_module
    policies = tuple(SiteEstimator(site=site, estimator="enumerate") for site in sites)
    point = tuple(map(_fraction, arguments))
    tangent = tuple(map(_fraction, direction))
    original = _checked_finite_unit(
        module,
        computation,
        point,
        tangent,
        policies,
        4,
        fuel,
    )
    extension = _checked_finite_unit(
        selected,
        computation,
        point,
        tangent,
        policies,
        8,
        fuel,
    )
    source = tuple(
        BernoulliCompletionAtom(*atom) for atom in _prior_histories(original.tree)
    )
    extended = tuple(
        BernoulliCompletionAtom(*atom) for atom in _prior_histories(extension.tree)
    )
    selector, left_address, right_address = (
        request.request.origin.dynamic_key()
        for request in (shape.selector, left, right)
    )
    auxiliary_sites = (
        (left_address, left_probability),
        (right_address, right_probability),
    )
    projected = _project_completion(source, extended, selector, *auxiliary_sites)
    return BernoulliCompletion(
        computation,
        point,
        tangent,
        selected,
        selector,
        auxiliary_sites,
        source,
        extended,
        projected,
        original.source_steps,
        extension.source_steps,
    )


__all__ = [
    "BernoulliCompletion",
    "BernoulliCompletionAtom",
    "plan_bernoulli_completion",
]
