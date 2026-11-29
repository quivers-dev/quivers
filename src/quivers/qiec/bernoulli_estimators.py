"""Exact and stochastic directional derivatives for checked finite Bernoulli sites."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from random import Random
from typing import Literal, cast

from quivers._values import HeldValue
from quivers.qiec._random_site_graph import (
    _Address,
    _check_first_order_graph,
    _random_computation,
)
from quivers.qiec.builtins import RANDOM, RANDOM_SAMPLE
from quivers.qiec.contracts import SiteEstimator
from quivers.qiec.differentiation import (
    ExactJvp,
    JvpLimit,
    JvpUnsupported,
    _bound,
    _Dual,
    _dual,
    _fraction,
    _ScalarDerivativeEvaluator,
)
from quivers.qiec.effects import EMPTY_ROW, EffectRequest
from quivers.qiec.evaluator import (
    FuelExhaustedError,
    RuntimeRequest,
    _Continue,
    _Frame,
    _Returned,
)
from quivers.qiec.families import FAMILIES
from quivers.qiec.identifiers import ComputationId, EffectInstanceId, SiteId
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.scope import Scope
from quivers.qiec.terms import (
    Bind,
    Call,
    DistributionValue,
    Local,
    Perform,
    PrimitiveApplication,
    Return,
    SiteValue,
    Value,
    Var,
)
from quivers.qiec.types import BOOL, REAL

type _Estimator = Literal["enumerate", "score", "measure"]


@dataclass(frozen=True, slots=True)
class BernoulliVisit:
    """A reached draw and its conditional probability at a source history.

    Parameters
    ----------
    site : SiteId
        The static identity named by the policy.
    address : tuple
        The checked evaluator's request address.
    prefix : tuple[bool, ...]
        The source choices preceding this request in the trace.
    estimator : {"enumerate", "score", "measure"}
        The policy declared for the static site of this occurrence.
    probability : Fraction
        The conditional probability of true.
    tangent : Fraction
        The exact directional derivative of that probability.
    omitted_score_cost : ExactJvp or None
        The source prefix cost whose primal is omitted from this score
        product. The full return and the cost's direct tangent remain.
    """

    site: SiteId
    address: _Address
    prefix: tuple[bool, ...]
    estimator: _Estimator
    probability: Fraction
    tangent: Fraction
    omitted_score_cost: ExactJvp | None = None


@dataclass(frozen=True, slots=True)
class BernoulliScoreDraw:
    """One stochastic choice made by the score estimator.

    Parameters
    ----------
    visit : BernoulliVisit
        The source occurrence and conditional law.
    choice : bool
        The outcome selected. Enumerated branches do not make these draws.
    """

    visit: BernoulliVisit
    choice: bool


@dataclass(frozen=True, slots=True)
class BernoulliWeakSelector:
    """One primal branch selector for a weak derivative.

    Parameters
    ----------
    visit : BernoulliVisit
        The source occurrence and conditional law.
    choice : bool
        The selected primal branch. Both branches contribute to the
        weak derivative, including the one this selector did not choose.
    """

    visit: BernoulliVisit
    choice: bool


@dataclass(frozen=True, slots=True)
class BernoulliGradientSample:
    """One realization of the chosen per-site derivative estimator.

    Parameters
    ----------
    value : Fraction
        The resulting estimate of the expected return.
    tangent : Fraction
        The resulting unbiased estimate of its directional derivative
        within the checked local fragment.
    visits : tuple[BernoulliVisit, ...]
        All visited requests in order, including deterministic enumeration.
    draws : tuple[BernoulliScoreDraw, ...]
        The stochastic choices in order. Enumeration may visit both
        conditional branches and a score choice visits only its own.
    selectors : tuple[BernoulliWeakSelector, ...]
        The primal selectors of weak derivative sites, in execution order.
    virtual_branches : tuple[tuple[bool, ...], ...]
        The actually launched weak derivative arms, as source prefixes.
        Both arms of each weak derivative appear in execution order.
    """

    value: Fraction
    tangent: Fraction
    visits: tuple[BernoulliVisit, ...]
    draws: tuple[BernoulliScoreDraw, ...]
    selectors: tuple[BernoulliWeakSelector, ...] = ()
    virtual_branches: tuple[tuple[bool, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class BernoulliBranch:
    """A conditional visit with one continuation for each Boolean result.

    Parameters
    ----------
    visit : BernoulliVisit
        The checked conditional draw.
    no, yes : ExactJvp or BernoulliBranch
        What the source does after false and true, respectively.
    """

    visit: BernoulliVisit
    no: ExactJvp | BernoulliBranch
    yes: ExactJvp | BernoulliBranch


type _Tree = ExactJvp | BernoulliBranch


@dataclass(frozen=True, slots=True)
class _WeakArm:
    """An individual weak branch to visit at its actual launch time.

    Parameters
    ----------
    prefix : tuple[bool, ...]
        The original choice history of the arm.
    tree : _Tree
        The conditional continuation to execute.
    """

    prefix: tuple[bool, ...]
    tree: _Tree


@dataclass(frozen=True, slots=True)
class BernoulliGradientPlan:
    """A finite addressed tree and its expected return and derivative.

    Parameters
    ----------
    computation : ComputationId
        The checked source computation being differentiated.
    exact : ExactJvp
        The exact expected return and its directional derivative,
        computed by enumerating every source trace.
    policies : tuple[SiteEstimator, ...]
        The explicit policies, ordered by static site identity.
    visits : tuple[BernoulliVisit, ...]
        The adaptive occurrences in the exhaustive trace tree.
    paths : int
        The number of complete source traces in that tree.
    source_steps : int
        The total measured reference-machine steps used to build the tree.
    tree : ExactJvp or BernoulliBranch
        The checked tree supplying both the exact and sampled results.
    """

    computation: ComputationId
    exact: ExactJvp
    policies: tuple[SiteEstimator, ...]
    visits: tuple[BernoulliVisit, ...]
    paths: int
    source_steps: int
    tree: ExactJvp | BernoulliBranch = field(repr=False)

    @property
    def replays(self) -> int:
        """Count the checked reference runs used during tree construction.

        Returns
        -------
        int
            The number of finished or choice-suspended replays.
        """
        return self.paths + len(self.visits)

    def sample(self, *, seed: int | None = None) -> BernoulliGradientSample:
        """Run the chosen mixture of enumeration, score and weak derivatives.

        The result estimates the same objective as `exact`. The draw list
        records only the score choices. The weak selector and virtual
        branch lists report the effects of the weak derivative separately.
        The execution does not rerun the original probabilistic program.
        Exact rational score weights may be large near the boundary.

        Parameters
        ----------
        seed : int or None
            An optional seed for the estimator's independent random draws.

        Returns
        -------
        BernoulliGradientSample
            A value, derivative estimate, and ordered stochastic choices.
        """
        return _draw(self.tree, Random(seed))


def _combine(visit: BernoulliVisit, no: ExactJvp, yes: ExactJvp) -> ExactJvp:
    """Apply the product rule to one conditional expectation.

    Parameters
    ----------
    visit : BernoulliVisit
        The conditional true probability and its tangent.
    no, yes : ExactJvp
        The values and derivatives from the two conditional branches.

    Returns
    -------
    ExactJvp
        The weighted value and its derivative.
    """
    p = visit.probability
    value = (1 - p) * no.value + p * yes.value
    derivative = (
        (1 - p) * no.tangent + p * yes.tangent + visit.tangent * (yes.value - no.value)
    )
    return ExactJvp(value, derivative)


def _assemble_finite_tree(
    records: dict[tuple[bool, ...], ExactJvp | BernoulliVisit],
) -> tuple[_Tree, ExactJvp]:
    """Assemble the checked finite tree and integrate its signed return.

    Parameters
    ----------
    records : dict
        Conditional requests and completed leaves, parents before children.

    Returns
    -------
    tuple
        The finite estimator tree and its exact expectation and derivative.
    """
    trees: dict[tuple[bool, ...], _Tree] = {}
    exact: dict[tuple[bool, ...], ExactJvp] = {}
    for prefix in reversed(records):
        result = records[prefix]
        if isinstance(result, ExactJvp):
            trees[prefix] = exact[prefix] = result
        else:
            no, yes = (*prefix, False), (*prefix, True)
            trees[prefix] = BernoulliBranch(result, trees.pop(no), trees.pop(yes))
            expected = _combine(result, exact.pop(no), exact.pop(yes))
            # Reject a plan during compilation, never a rare score outcome.
            _bound(expected.value, expected.tangent)
            exact[prefix] = expected
    return trees[()], exact[()]


def _draw(tree: _Tree, random: Random) -> BernoulliGradientSample:
    """Interpret the three estimator policies on one checked tree.

    Parameters
    ----------
    tree : _Tree
        The exhaustive conditional tree.
    random : Random
        Independent uniform integer randomness used for exact rational draws.

    Returns
    -------
    BernoulliGradientSample
        A realization of the mixed estimator.
    """

    def choose(visit: BernoulliVisit) -> bool:
        """Draw the Boolean outcome at one stochastic policy visit.

        Parameters
        ----------
        visit : BernoulliVisit
            The reached score or measure occurrence.

        Returns
        -------
        bool
            An exact Bernoulli choice under its conditional probability.
        """
        p = visit.probability
        return random.randrange(p.denominator) < p.numerator

    return _interpret(tree, choose)


def _interpret(
    tree: _Tree, choose: Callable[[BernoulliVisit], bool]
) -> BernoulliGradientSample:
    """Interpret the finite policies using the supplied selector outcomes.

    Parameters
    ----------
    tree : _Tree
        The checked conditional tree.
    choose : Callable
        The action for the next actual score draw or weak selector.

    Returns
    -------
    BernoulliGradientSample
        The mixed estimator driven by exactly those selector outcomes.
    """
    pending: list[_Tree | _WeakArm | tuple[BernoulliVisit, bool | None]] = [tree]
    values: list[ExactJvp] = []
    visits: list[BernoulliVisit] = []
    draws: list[BernoulliScoreDraw] = []
    selectors: list[BernoulliWeakSelector] = []
    virtual_branches: list[tuple[bool, ...]] = []
    while pending:
        next_ = pending.pop()
        if isinstance(next_, ExactJvp):
            values.append(next_)
        elif isinstance(next_, _WeakArm):
            virtual_branches.append(next_.prefix)
            pending.append(next_.tree)
        elif isinstance(next_, BernoulliBranch):
            visit = next_.visit
            visits.append(visit)
            if visit.estimator == "enumerate":
                pending.extend(((visit, None), next_.yes, next_.no))
            else:
                answer = choose(visit)
                if visit.estimator == "measure":
                    selectors.append(BernoulliWeakSelector(visit, answer))
                    no = _WeakArm((*visit.prefix, False), next_.no)
                    yes = _WeakArm((*visit.prefix, True), next_.yes)
                    pending.extend(((visit, answer), yes, no))
                else:
                    draws.append(BernoulliScoreDraw(visit, answer))
                    pending.extend(((visit, answer), next_.yes if answer else next_.no))
        else:
            visit, answer = next_
            result = values.pop()
            if answer is None:
                values.append(_combine(visit, values.pop(), result))
            elif visit.estimator == "measure":
                no, yes = values.pop(), result
                selected = yes if answer else no
                weak = visit.tangent * (yes.value - no.value)
                values.append(ExactJvp(selected.value, selected.tangent + weak))
            else:
                probability = visit.probability if answer else 1 - visit.probability
                tangent = visit.tangent if answer else -visit.tangent
                cost = result.value
                if visit.omitted_score_cost is not None:
                    cost -= visit.omitted_score_cost.value
                gradient = result.tangent + cost * tangent / probability
                values.append(ExactJvp(result.value, gradient))
    (result,) = values
    return BernoulliGradientSample(
        result.value,
        result.tangent,
        tuple(visits),
        tuple(draws),
        tuple(selectors),
        tuple(virtual_branches),
    )


def _probability_argument(value: DistributionValue) -> Value:
    """Require the admitted nominal scalar Bernoulli parameterization.

    Parameters
    ----------
    value : DistributionValue
        The source constructor of the sampleable.

    Returns
    -------
    Value
        The scalar probability operand.

    Raises
    ------
    JvpUnsupported
        If the constructor is unspecialized, plated, or has other parameters.
    """
    if (
        value.family != FAMILIES["Bernoulli"].id
        or value.name != "Bernoulli"
        or not value.plate.empty
        or tuple(name for name, _ in value.arguments) != ("probs",)
    ):
        raise JvpUnsupported("site estimation requires unplated Bernoulli(probs=...)")
    return value.arguments[0][1]


def _check_request(request: EffectRequest, instance: EffectInstanceId) -> None:
    """Require a direct checked sample on the selected nominal instance.

    Parameters
    ----------
    request : EffectRequest
        The source operation being checked.
    instance : EffectInstanceId
        The unique Random instance opened by the selected computation.

    Raises
    ------
    JvpUnsupported
        If it is not a directly constructed Boolean Bernoulli sample.
    """
    if (
        request.instance != instance
        or request.effect != RANDOM
        or request.operation != RANDOM_SAMPLE
        or request.result_type != BOOL
        or request.static_arguments != (BOOL,)
    ):
        raise JvpUnsupported(
            "site estimation requires Random.sample[Bool] on one instance"
        )
    site, sampleable = request.arguments
    if not isinstance(site, SiteValue) or not isinstance(sampleable, DistributionValue):
        raise JvpUnsupported(
            "site estimation requires a direct site and Bernoulli constructor"
        )
    _probability_argument(sampleable)


def _independent_cost_binding(
    owner: NamedComputation, methods: Mapping[SiteId, _Estimator]
) -> Local:
    """Check an additive Real cost bound before the unique direct score draw.

    Parameters
    ----------
    owner : NamedComputation
        The validated scalar entry.
    methods : Mapping[SiteId, _Estimator]
        Its already validated estimator policies.

    Returns
    -------
    Local
        The exact prefix binding of the cost.

    Raises
    ------
    JvpUnsupported
        If the source or policy leaves this single-site additive fragment.
    """
    cost = owner.body
    if (
        not isinstance(cost, Bind)
        or cost.binder.type != REAL
        or not isinstance(cost.first, Call)
        or cost.first.effects != EMPTY_ROW
    ):
        raise JvpUnsupported(
            "score cost omission requires a pure Real cost bound before the draw"
        )
    draw = cost.then
    if not isinstance(draw, Bind) or not isinstance(draw.first, Perform):
        raise JvpUnsupported("score cost omission requires one direct Bernoulli draw")
    origin = draw.first.request.origin
    if (
        draw.first.request.instance != owner.type.effects.entries[0].instance
        or origin.dynamic_path
        or origin.resumption_path
        or origin.relation != "preserve"
        or origin.parents
        or dict(methods) != {origin.static_site: "score"}
    ):
        raise JvpUnsupported(
            "score cost omission requires one policy at the original Bernoulli score site"
        )
    signal = draw.then
    if (
        not isinstance(signal, Bind)
        or signal.binder.type != REAL
        or signal.binder == cost.binder
        or not isinstance(signal.first, Call)
        or signal.first.effects != EMPTY_ROW
        or not isinstance(signal.then, Return)
    ):
        raise JvpUnsupported(
            "score cost omission needs a distinct pure Real continuation component"
        )
    total = signal.then.value
    parts = (Var(local=cost.binder), Var(local=signal.binder))
    if (
        not isinstance(total, PrimitiveApplication)
        or total.primitive != PRIMITIVES["add_real"].id
        or total.arguments not in (parts, parts[::-1])
    ):
        raise JvpUnsupported(
            "score cost omission requires the exact sum of the two source bindings"
        )
    return cost.binder


class _NeedChoice(Exception):
    """A replay reached the next unresolved conditional draw.

    Parameters
    ----------
    visit : BernoulliVisit
        The pending request and its exact conditional probability.
    """

    def __init__(self, visit: BernoulliVisit) -> None:
        super().__init__(visit.address)
        self.visit = visit


class _BernoulliEvaluator(_ScalarDerivativeEvaluator):
    """Evaluate one exact source path through the reference machine.

    Parameters
    ----------
    module : QiecModule
        The validated module containing its actual callees.
    instance : EffectInstanceId
        The sole open Random instance whose requests are replayed.
    fuel : int
        Maximum evaluator steps during each replay.
    prefix : tuple[bool, ...]
        The known choices in this replay.
    methods : Mapping[SiteId, _Estimator]
        The per-static-site policies.
    omitted_cost : Local or None
        The statically checked Real binding read before the unique score draw.
    """

    def __init__(
        self,
        module: QiecModule,
        instance: EffectInstanceId,
        fuel: int,
        prefix: tuple[bool, ...],
        methods: Mapping[SiteId, _Estimator],
        omitted_cost: Local | None = None,
    ) -> None:
        super().__init__(module=module, fuel=fuel)
        self.instance = instance
        self.prefix = prefix
        self.methods = methods
        self.omitted_cost = omitted_cost
        self.seen: set[_Address] = set()

    def _value(self, value: Value, environment: Mapping[Local, object]) -> object:
        """Evaluate exact operands including a Bernoulli's probability.

        Parameters
        ----------
        value : Value
            The admitted expression being evaluated.
        environment : Mapping[Local, object]
            Its checked runtime scope.

        Returns
        -------
        object
            The normal exact operand, site label, or dual probability.

        Raises
        ------
        JvpUnsupported
            If a reached distribution has no admitted probability.
        """
        if isinstance(value, SiteValue):
            return value.label
        if isinstance(value, DistributionValue):
            return self._value(_probability_argument(value), environment)
        return super()._value(value, environment)

    def _dispatch(
        self,
        request: RuntimeRequest,
        environment: Scope[Local, HeldValue],
        stack: list[_Frame],
        search_index: int,
    ) -> _Continue:
        """Run authored control or enumerate the next Random request.

        Parameters
        ----------
        request : RuntimeRequest
            The already evaluated, canonically addressed request.
        environment : Scope[Local, HeldValue]
            The scope to continue into after its Boolean answer.
        stack : list[_Frame]
            The reference machine's continuation, preserved intact.
        search_index : int
            The reference handler search position. Only the open Random
            instance is answered by the estimator.

        Returns
        -------
        _Continue
            The reference machine state after a recorded choice.

        Raises
        ------
        JvpUnsupported
            If a probability is inadmissible, a dynamic address repeats,
            or a reached site has no declared policy.
        _NeedChoice
            If this is the first request beyond the replay prefix.
        """
        if request.instance != self.instance:
            return cast(
                _Continue, super()._dispatch(request, environment, stack, search_index)
            )
        address = request.address
        position = len(self.seen)
        if address in self.seen:
            raise JvpUnsupported(
                f"repeated Bernoulli address along a trace {address!r}"
            )
        self.seen.add(address)
        _, p = request.arguments
        if not isinstance(p, _Dual) or not 0 < p.value < 1:
            raise JvpUnsupported(
                "conditional Bernoulli probabilities must be strictly between zero and one"
            )
        static_site = request.core.origin.static_site
        method = self.methods.get(static_site)
        if method is None:
            raise JvpUnsupported(f"missing estimator for reached site {static_site}")
        if position == len(self.prefix):
            omitted = None
            if self.omitted_cost is not None:
                cost = environment.get(self.omitted_cost)
                if position or not isinstance(cost, _Dual):
                    raise JvpUnsupported(
                        "score cost omission requires one draw with a live exact prefix cost"
                    )
                omitted = ExactJvp(cost.value, cost.tangent)
            raise _NeedChoice(
                BernoulliVisit(
                    static_site,
                    address,
                    self.prefix,
                    method,
                    p.value,
                    p.tangent,
                    omitted_score_cost=omitted,
                )
            )
        value = self.numbers.number("truth", self.prefix[position])
        return _Continue(
            current=_Returned(value=value),
            environment=environment,
            resumption_path=request.resumption_path,
        )


@dataclass(slots=True)
class _BernoulliWork:
    """Share a hard evaluator-step budget across exact prefix replays.

    Parameters
    ----------
    maximum : int
        The maximum total evaluator ticks across the selected traversals.
    label : str
        The check to name when its shared budget runs out.
    spent : int
        The actual number of observed ticks, including an unfinished prefix.
    """

    maximum: int
    label: str
    spent: int = 0


def plan_bernoulli_gradient(
    module: QiecModule,
    computation: ComputationId,
    arguments: tuple[int | Fraction, ...],
    direction: tuple[int | Fraction, ...],
    policies: tuple[SiteEstimator, ...],
    *,
    max_paths: int = 1_024,
    fuel: int = 65_536,
    omit_independent_cost: bool = False,
) -> BernoulliGradientPlan:
    """Build a checked, bounded per-site Bernoulli estimator.

    The entry must take scalar reals and return a scalar real with one
    nominal Random instance in its row. The fragment admits ordinary
    sequencing, conditionals, calls and direct scalar Boolean draws
    from Bernoulli probabilities. It also admits cases over closed
    monomorphic families with scalar fields, and total authored handlers
    on non-Random instances with scalar parameters and no introduced
    effects. Enumeration preserves the distinct shots of those handlers
    and of their checked discharge. Every reached site needs one explicit
    `enumerate`, `score` or `measure` policy. The conditional probabilities must
    be strictly interior, and comparisons must be locally stable under
    the exact scalar derivative rules.

    The plan exhausts every source choice at the given point to get
    the exact expected value and directional derivative. Sampling its
    chosen estimator is a separate operation with its own draw record.
    A checked opt-in can omit an additive prefix cost from a single
    Bernoulli score product while retaining all direct derivatives.

    Parameters
    ----------
    module : QiecModule
        The checked source compilation unit.
    computation : ComputationId
        The named computation whose expected return is differentiated.
    arguments : tuple[int or Fraction, ...]
        Exact parameter values in source order.
    direction : tuple[int or Fraction, ...]
        Their exact directional tangents.
    policies : tuple[SiteEstimator, ...]
        One method declaration for every reached static site.
    max_paths : int
        The maximum number of complete source traces.
    fuel : int
        The maximum reference evaluator steps for each replay.
    omit_independent_cost : bool
        Certify one original score draw following a pure Real cost call
        and a return that adds its binding to a pure Real continuation
        result. Omit the cost only from the random score product.

    Returns
    -------
    BernoulliGradientPlan
        The exhaustive checked expectation and sampled estimator.

    Raises
    ------
    JvpUnsupported
        If the source, a probability, or its estimator policy is outside
        the finite first-order fragment.
    JvpLimit
        If exhaustion requires too many traces or steps.
    ValueError
        If an input, declaration name, or resource limit is malformed.
    """
    return _plan_bernoulli_gradient(
        module,
        computation,
        arguments,
        direction,
        policies,
        max_paths=max_paths,
        fuel=fuel,
        omit_independent_cost=omit_independent_cost,
    )


def _plan_bernoulli_gradient(
    module: QiecModule,
    computation: ComputationId,
    arguments: tuple[int | Fraction, ...],
    direction: tuple[int | Fraction, ...],
    policies: tuple[SiteEstimator, ...],
    *,
    max_paths: int,
    fuel: int,
    omit_independent_cost: bool = False,
    work: _BernoulliWork | None = None,
) -> BernoulliGradientPlan:
    """Check and enumerate a finite program, optionally sharing a work cap.

    Parameters
    ----------
    module : QiecModule
        The checked source.
    computation : ComputationId
        Its selected scalar entry.
    arguments, direction : tuple of int or Fraction
        The exact source coordinates and direction.
    policies : tuple of SiteEstimator
        The selected nominal estimator at each reached static site.
    max_paths, fuel : int
        Limits on complete histories and evaluator ticks per prefix.
    omit_independent_cost : bool
        Whether to check and use the supported score cost omission.
    work : _BernoulliWork or None
        An optional aggregate evaluator-step budget shared with other traversals.

    Returns
    -------
    BernoulliGradientPlan
        The actual enumerated source law and directional action.

    Raises
    ------
    ValueError
        If inputs, policies or limits are malformed.
    JvpUnsupported
        If the checked source or a reached operation leaves the fragment.
    JvpLimit
        If the path or work budget is exhausted.
    """
    for name, limit in (("max_paths", max_paths), ("fuel", fuel)):
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(omit_independent_cost) is not bool:
        raise ValueError("omit_independent_cost must be Boolean")
    registry, owner = _random_computation(module, computation, "Bernoulli")
    if not len(arguments) == len(direction) == len(owner.parameters):
        raise ValueError("arguments and direction must match the computation's arity")
    methods: dict[SiteId, _Estimator] = {}
    for policy in policies:
        if policy.site in methods:
            raise ValueError(f"duplicate estimator for site {policy.site}")
        if policy.estimator not in ("enumerate", "score", "measure"):
            raise JvpUnsupported(
                f"unsupported Bernoulli estimator {policy.estimator!r}"
            )
        methods[policy.site] = policy.estimator
    _check_first_order_graph(
        module,
        owner,
        "Bernoulli",
        _check_request,
        allow_closed_cases=True,
        allow_authored_control=True,
    )
    omitted_cost = (
        _independent_cost_binding(owner, methods) if omit_independent_cost else None
    )
    instance = owner.type.effects.entries[0].instance
    environment = {
        parameter: _dual(_fraction(value), _fraction(tangent), True)
        for parameter, value, tangent in zip(
            owner.parameters, arguments, direction, strict=True
        )
    }

    records: dict[tuple[bool, ...], ExactJvp | BernoulliVisit] = {}
    visits: list[BernoulliVisit] = []
    pending: list[tuple[bool, ...]] = [()]
    paths = 1
    source_steps = 0
    while pending:
        prefix = pending.pop()
        remaining = fuel if work is None else work.maximum - work.spent
        if work is not None and remaining <= 0:
            raise JvpLimit(f"{work.label} exceeds {work.maximum} reference steps")
        evaluator = _BernoulliEvaluator(
            module, instance, min(fuel, remaining), prefix, methods, omitted_cost
        )
        try:
            result = evaluator.evaluate_validated(owner.body, registry, environment)
        except _NeedChoice as choice:
            records[prefix] = choice.visit
            visits.append(choice.visit)
            paths += 1
            if paths > max_paths:
                raise JvpLimit(
                    f"Bernoulli enumeration exceeds {max_paths} complete paths"
                ) from None
            pending.extend(((*prefix, True), (*prefix, False)))
        except FuelExhaustedError as error:
            if work is not None and remaining <= fuel:
                raise JvpLimit(
                    f"{work.label} exceeds {work.maximum} reference steps"
                ) from error
            raise JvpLimit(
                f"Bernoulli replay exceeded its step budget of {fuel} at {prefix!r}"
            ) from error
        else:
            assert isinstance(result, _Dual) and len(evaluator.seen) == len(prefix)
            records[prefix] = ExactJvp(result.value, result.tangent)
        finally:
            source_steps += evaluator._steps
            if work is not None:
                work.spent += evaluator._steps
    reached = {visit.site for visit in visits}
    unused = sorted(str(site) for site in methods if site not in reached)
    if unused:
        raise JvpUnsupported(
            f"estimator policies name unreached sites: {', '.join(unused)}"
        )

    tree, exact = _assemble_finite_tree(records)
    ordered = tuple(sorted(policies, key=lambda policy: str(policy.site)))
    return BernoulliGradientPlan(
        computation, exact, ordered, tuple(visits), paths, source_steps, tree
    )


__all__ = [
    "BernoulliBranch",
    "BernoulliGradientPlan",
    "BernoulliGradientSample",
    "BernoulliScoreDraw",
    "BernoulliVisit",
    "BernoulliWeakSelector",
    "plan_bernoulli_gradient",
]
