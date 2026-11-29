"""Checkpointed reverse differentiation of scalar iterations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast
from fractions import Fraction

from quivers._values import HeldValue
from quivers.qiec._random_site_graph import _Address, _random_computation
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.contracts import DerivativeSemantics
from quivers.qiec.differentiation import (
    JvpLimit,
    JvpUnsupported,
    _bound,
    _fraction,
    _prepare_scalar,
    _ReverseEvaluator,
    _ReverseNumber,
)
from quivers.qiec.evaluator import RuntimeRequest, _Continue, _Frame, _Returned
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.normal_pathwise import _check_request, _normal_arguments
from quivers.qiec.polynomial_laws import PolynomialLawUnsupported, _scalar
from quivers.qiec.scope import Scope
from quivers.qiec.terms import (
    Bind,
    Call,
    DistributionValue,
    If,
    Local,
    Perform,
    Return,
    SiteValue,
    Value,
    Var,
)
from quivers.qiec.types import REAL


@dataclass(frozen=True, slots=True)
class ExactCheckpointedGradient:
    """A finite iteration's output, exact gradient, and replay counts.

    Parameters
    ----------
    value : Fraction
        The state after all transitions.
    gradient : tuple[Fraction, ...]
        Derivatives with respect to the initial state and shared parameters.
    replay_steps : int
        Transitions executed for a primal checkpoint without a reverse graph.
    reverse_steps : int
        Transitions executed with their reverse graph, once per iterate.
    peak_saved_states : int
        The maximum number of simultaneously saved state checkpoints,
        including the initial state for a nonempty iteration.
    """

    value: Fraction
    gradient: tuple[Fraction, ...]
    replay_steps: int
    reverse_steps: int
    peak_saved_states: int

    @property
    def semantics(self) -> DerivativeSemantics:
        """Report the exact finite composition that was differentiated.

        Returns
        -------
        DerivativeSemantics
            The iteration count, or exact identity for the empty iteration.
        """
        if self.reverse_steps:
            return DerivativeSemantics.unrolled_iterations(self.reverse_steps)
        return DerivativeSemantics.exact()


@dataclass(frozen=True, slots=True)
class ExactCheckpointCertificate:
    """The checkpointed derivative of a verified source iteration.

    Parameters
    ----------
    primal, transition : ComputationId
        The checked iteration and the computation it calls at each step.
    arguments : tuple[Fraction, ...]
        The initial state followed by the shared parameters.
    steps : int
        The count derived from the checked iteration body.
    sweep : ExactCheckpointedGradient
        The exact final value, ordered gradient and measured replay counts.
    """

    primal: ComputationId
    transition: ComputationId
    arguments: tuple[Fraction, ...]
    steps: int
    sweep: ExactCheckpointedGradient


def _checkpoint_chain_length(
    primal: NamedComputation, transition: NamedComputation
) -> int:
    """Verify a straight chain of nominal calls in a checked body.

    Parameters
    ----------
    primal : NamedComputation
        The named iteration from the checked module.
    transition : NamedComputation
        The named transition whose result is the next state.

    Returns
    -------
    int
        The number of checked transition applications.

    Raises
    ------
    JvpUnsupported
        If a signature, callee, operand or return does not fit the chain.
    """
    try:
        _scalar(primal)
        _scalar(transition)
    except PolynomialLawUnsupported as error:
        raise JvpUnsupported(str(error)) from error
    return _checkpoint_calls(primal, transition)


def _checkpoint_calls(primal: NamedComputation, transition: NamedComputation) -> int:
    """Count an ordered chain after checking its endpoint signatures.

    Parameters
    ----------
    primal, transition : NamedComputation
        The checked iteration and its only permitted callee.

    Returns
    -------
    int
        The number of checked calls.

    Raises
    ------
    JvpUnsupported
        If any call changes the callee, state flow or shared arguments.
    """
    if not primal.parameters or len(primal.parameters) != len(transition.parameters):
        raise JvpUnsupported(
            "needs matching scalar signatures with a state in the first position"
        )

    body = primal.body
    state, *parameters = primal.parameters
    shared = tuple(Var(local=parameter) for parameter in parameters)
    steps = 0
    while isinstance(body, (Bind, Call)):
        call = body.first if isinstance(body, Bind) else body
        position = steps + 1
        if not isinstance(call, Call) or call.callee != transition.id:
            raise JvpUnsupported(f"step {position} must call the declared transition")
        if call.arguments != (Var(local=state), *shared):
            raise JvpUnsupported(
                f"step {position} must pass the current state and unchanged "
                "parameters in order"
            )
        steps = position
        if isinstance(body, Call):
            return steps
        state = body.binder
        body = body.then
    if not isinstance(body, Return) or body.value != Var(local=state):
        raise JvpUnsupported("must return the final state of the transition chain")
    return steps


class _CheckpointSweep:
    """Recompute deterministic state checkpoints in reverse segment order.

    Parameters
    ----------
    module : QiecModule
        The transition's checked module.
    transition : NamedComputation
        The checked scalar transition.
    registry : KernelRegistry
        The registry used to check that transition.
    initial : Fraction
        The exact initial state.
    parameters : tuple[Fraction, ...]
        The exact parameters shared by every transition.
    fuel : int
        The reference step bound per transition.
    max_work : int
        The bound on transition evaluations, including replays.
    """

    def __init__(
        self,
        module: QiecModule,
        transition: NamedComputation,
        registry: KernelRegistry,
        initial: Fraction,
        parameters: tuple[Fraction, ...],
        fuel: int,
        max_work: int,
    ) -> None:
        self.module = module
        self.transition = transition
        self.registry = registry
        self.parameters = parameters
        self.fuel = fuel
        self.max_work = max_work
        self.checkpoints = [initial]
        self.peak_saved_states = 1
        self.final: Fraction | None = None
        self.parameter_gradient = [Fraction()] * len(parameters)
        self.replay_steps = 0
        self.reverse_steps = 0

    def _evaluate(
        self, state: Fraction, *, record: bool
    ) -> tuple[Fraction, tuple[Fraction, ...]]:
        """Run a single transition and charge its actual evaluation.

        Parameters
        ----------
        state : Fraction
            The transition's input state.
        record : bool
            Whether to differentiate the transition.

        Returns
        -------
        tuple[Fraction, tuple[Fraction, ...]]
            The resulting state and the ordered gradient if recorded.

        Raises
        ------
        JvpLimit
            If the run cannot afford another transition evaluation.
        """
        return self._advance(
            _ReverseEvaluator(self.module, self.fuel), state, record=record
        )

    def _advance(
        self, evaluator: _ReverseEvaluator, state: Fraction, *, record: bool
    ) -> tuple[Fraction, tuple[Fraction, ...]]:
        """Run one scalar transition using the chosen exact interpretation.

        Parameters
        ----------
        evaluator : _ReverseEvaluator
            A fresh local evaluator for this transition.
        state : Fraction
            The starting state.
        record : bool
            Whether to record a local reverse graph.

        Returns
        -------
        tuple[Fraction, tuple[Fraction, ...]]
            The successor state and the local gradient when recorded.

        Raises
        ------
        JvpLimit
            If the run cannot afford another transition evaluation.
        """
        if self.replay_steps + self.reverse_steps == self.max_work:
            raise JvpLimit("checkpointed gradient transition limit exhausted")
        point = (state, *self.parameters)
        output = evaluator.run(self.transition, self.registry, point, record=record)
        if record:
            self.reverse_steps += 1
            return output.value, evaluator.gradient(output, len(point))
        self.replay_steps += 1
        return output.value, ()

    def _evaluate_at(
        self, position: int, state: Fraction, *, record: bool
    ) -> tuple[Fraction, tuple[Fraction, ...]]:
        """Evaluate a transition at one absolute position in the chain.

        Parameters
        ----------
        position : int
            The zero-based position, unused for a deterministic transition.
        state : Fraction
            Its starting state.
        record : bool
            Whether to return the local gradient.

        Returns
        -------
        tuple[Fraction, tuple[Fraction, ...]]
            The successor state and the local gradient when recorded.
        """
        return self._evaluate(state, record=record)

    def pullback(self, steps: int, cotangent: Fraction, *, start: int = 0) -> Fraction:
        """Propagate a segment-end seed back to its saved initial state.

        Parameters
        ----------
        steps : int
            The number of transitions in the nonempty segment.
        cotangent : Fraction
            The adjoint at the end of the segment.
        start : int
            The segment's absolute first transition position.

        Returns
        -------
        Fraction
            The adjoint of its starting state. Shared parameter
            contributions are accumulated across the segment.
        """
        if steps == 1:
            after, gradient = self._evaluate_at(
                start, self.checkpoints[-1], record=True
            )
            if self.final is None:
                self.final = after
            for index, partial in enumerate(gradient[1:]):
                self.parameter_gradient[index] += cotangent * partial
            before = cotangent * gradient[0]
            _bound(before, *self.parameter_gradient)
            return before

        left = steps // 2
        middle = self.checkpoints[-1]
        for position in range(start, start + left):
            middle, _ = self._evaluate_at(position, middle, record=False)
        self.checkpoints.append(middle)
        del middle
        self.peak_saved_states = max(self.peak_saved_states, len(self.checkpoints))
        middle_cotangent = self.pullback(steps - left, cotangent, start=start + left)
        self.checkpoints.pop()
        return self.pullback(left, middle_cotangent, start=start)

    def finish(self, steps: int) -> ExactCheckpointedGradient:
        """Differentiate the nonempty chain and collect its actual counters.

        Parameters
        ----------
        steps : int
            The checked length of the iteration.

        Returns
        -------
        ExactCheckpointedGradient
            The final value, ordered gradient and sweep counters.

        Raises
        ------
        JvpLimit
            If the bisection nesting bound is exhausted.
        """
        try:
            cotangent = self.pullback(steps, Fraction(1))
        except RecursionError as error:
            raise JvpLimit("checkpoint nesting limit exhausted") from error
        assert self.final is not None
        return ExactCheckpointedGradient(
            self.final,
            (cotangent, *self.parameter_gradient),
            self.replay_steps,
            self.reverse_steps,
            self.peak_saved_states,
        )


def exact_checkpointed_gradient(
    module: QiecModule,
    computation: str,
    initial: int | Fraction,
    arguments: tuple[int | Fraction, ...],
    steps: int,
    *,
    max_work: int = 65_536,
    fuel: int = 65_536,
) -> ExactCheckpointedGradient:
    """Differentiate a finite scalar iteration using deterministic replay.

    The transition takes its current state followed by the parameters
    shared across all steps. It runs in the closed regular scalar fragment
    of :func:`~quivers.qiec.differentiation.exact_gradient`. The schedule
    saves a midpoint state, reverses the second segment, and restores the
    earlier state to reverse the first segment. Every visited transition
    must satisfy the derivative fragment's strict arithmetic and branch
    conditions, including transitions with zero output cotangent.

    For positive ``steps``, the schedule saves at most one state per
    bisection level plus the initial state. Each step is differentiated
    once and may also replay once at each containing bisection level.
    These counts are in units of transitions and saved scalar states.

    Parameters
    ----------
    module : QiecModule
        The checked module declaring the transition.
    computation : str
        The name of the scalar transition.
    initial : int or Fraction
        The initial state of the iteration.
    arguments : tuple[int or Fraction, ...]
        The shared parameters in positional order.
    steps : int
        The nonnegative number of iterations.
    max_work : int
        The maximum number of transition evaluations, including replays.
    fuel : int
        The maximum reference machine steps per transition.

    Returns
    -------
    ExactCheckpointedGradient
        The output, ordered gradient and measured replay counts.

    Raises
    ------
    JvpUnsupported
        If the transition is outside the closed scalar fragment.
    JvpBoundaryError
        If an input-dependent comparison is at equality.
    JvpLimit
        If bounded work, fuel or arithmetic is exhausted.
    ValueError
        If an argument or resource limit is malformed.
    """
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if type(max_work) is not int or max_work < 1:
        raise ValueError("max_work must be a positive integer")
    registry, transition = _prepare_scalar(module, computation, fuel)
    if len(transition.parameters) != len(arguments) + 1:
        raise ValueError("state and arguments must match the transition's arity")
    state = _fraction(initial)
    parameters = tuple(map(_fraction, arguments))
    _bound(state, *parameters)
    if steps == 0:
        return ExactCheckpointedGradient(
            state, (Fraction(1), *((Fraction(),) * len(parameters))), 0, 0, 0
        )
    if steps > max_work:
        raise JvpLimit("checkpointed gradient transition limit exhausted")
    sweep = _CheckpointSweep(
        module, transition, registry, state, parameters, fuel, max_work
    )
    return sweep.finish(steps)


def _certify_checkpoint_gradient(
    module: QiecModule,
    primal: NamedComputation,
    transition: NamedComputation,
    steps: int,
    arguments: tuple[int | Fraction, ...],
    *,
    max_work: int,
    fuel: int,
) -> ExactCheckpointCertificate:
    """Differentiate the verified iteration at an exact argument point.

    Parameters
    ----------
    module : QiecModule
        The checked owner of the iteration and transition.
    primal, transition : NamedComputation
        The verified iteration and transition.
    steps : int
        The number of calls derived from the checked iteration.
    arguments : tuple of int or Fraction
        The initial state and shared parameters in declared order.
    max_work : int
        The bound on all transition evaluations.
    fuel : int
        The reference step limit for each transition evaluation.

    Returns
    -------
    ExactCheckpointCertificate
        The checked source identities, argument point and measured sweep.

    Raises
    ------
    ValueError
        If the argument point or limits are malformed.
    JvpUnsupported
        If a reached transition is outside the regular derivative fragment.
    JvpLimit
        If the sweep exhausts a resource limit.
    """
    if len(arguments) != len(primal.parameters):
        raise ValueError("arguments must match the checkpoint primal's arity")
    point = tuple(map(_fraction, arguments))
    result = exact_checkpointed_gradient(
        module,
        transition.name,
        point[0],
        point[1:],
        steps,
        max_work=max_work,
        fuel=fuel,
    )
    return ExactCheckpointCertificate(primal.id, transition.id, point, steps, result)


class _NormalCheckpointEvaluator(_ReverseEvaluator):
    """Answer exactly one checked Normal request at its original call ordinal.

    Parameters
    ----------
    module : QiecModule
        The module owning the checked chain and transition.
    fuel : int
        The local evaluation step limit.
    position : int
        The zero-based transition position in the original chain.
    address : _Address
        The full replay address supplied for this position.
    noise : Fraction
        The fixed standard-normal coordinate at that address.
    """

    def __init__(
        self,
        module: QiecModule,
        fuel: int,
        position: int,
        address: _Address,
        noise: Fraction,
    ) -> None:
        super().__init__(module, fuel)
        self.position = position
        self.address = address
        self.noise = noise

    def _begin_run(self) -> None:
        """Start the source Call with its original per-run serial offset."""
        super()._begin_run()
        self._call_serial = self.position

    def _value(self, value: Value, environment: Mapping[Local, object]) -> object:
        """Interpret scalar values and the checked Normal request operands.

        Parameters
        ----------
        value : Value
            The checked value.
        environment : Mapping[Local, object]
            The scope of its operands.

        Returns
        -------
        object
            The exact value, site label, or pair of differentiable operands.
        """
        if isinstance(value, SiteValue):
            return value.label
        if isinstance(value, DistributionValue):
            return tuple(
                self._value(operand, environment)
                for operand in _normal_arguments(value)
            )
        return super()._value(value, environment)

    def _dispatch(
        self,
        request: RuntimeRequest,
        environment: Scope[Local, HeldValue],
        stack: list[_Frame],
        search_index: int,
    ) -> _Continue:
        """Replay fixed base noise while differentiating both Normal operands.

        Parameters
        ----------
        request : RuntimeRequest
            The checked, fully addressed Normal request.
        environment : Scope[Local, HeldValue]
            The scope to restore after answering it.
        stack : list[_Frame]
            The unchanged reference continuation.
        search_index : int
            The start of ordinary handler search, unused by this exact replay.

        Returns
        -------
        _Continue
            The original continuation receiving the pathwise draw.

        Raises
        ------
        JvpUnsupported
            If the tape address differs or the scale is not strictly positive.
        """
        if request.address != self.address:
            raise JvpUnsupported(
                f"Normal checkpoint replay address differs at step {self.position + 1}"
            )
        _, operands = request.arguments
        location, scale = cast(tuple[_ReverseNumber, _ReverseNumber], operands)
        if scale.value <= 0:
            raise JvpUnsupported(
                "Normal checkpoint replay needs a strictly positive scale"
            )
        shifted = self._calculate("mul_real", (scale, self._constant(self.noise)))
        value = self._calculate("add_real", (location, shifted))
        return _Continue(
            current=_Returned(value=value),
            environment=environment,
            resumption_path=request.resumption_path,
        )


class _NormalCheckpointSweep(_CheckpointSweep):
    """Replay an immutable external noise tape at absolute transition positions.

    Parameters
    ----------
    module : QiecModule
        The checked source.
    call : NamedComputation
        A checked Call and its source caller's parameter bindings.
    registry : KernelRegistry
        The registry used to validate the source.
    initial : Fraction
        The exact initial state.
    parameters : tuple[Fraction, ...]
        The exact parameters shared across the series.
    tape : tuple
        The originally addressed base-noise coordinates, in source order.
    fuel, max_work : int
        The respective local step and global transition limits.
    """

    def __init__(
        self,
        module: QiecModule,
        call: NamedComputation,
        registry: KernelRegistry,
        initial: Fraction,
        parameters: tuple[Fraction, ...],
        tape: tuple[tuple[_Address, int | Fraction], ...],
        fuel: int,
        max_work: int,
    ) -> None:
        super().__init__(module, call, registry, initial, parameters, fuel, max_work)
        self.tape = tape

    def _evaluate_at(
        self, position: int, state: Fraction, *, record: bool
    ) -> tuple[Fraction, tuple[Fraction, ...]]:
        """Read the same immutable coordinate on every evaluation of this step.

        Parameters
        ----------
        position : int
            The position in the original iteration, including during replay.
        state : Fraction
            The reconstructed starting state.
        record : bool
            Whether to return the local gradient.

        Returns
        -------
        tuple[Fraction, tuple[Fraction, ...]]
            The exact successor and its local gradient when recorded.

        Raises
        ------
        ValueError
            If this tape entry is malformed.
        """
        entry = self.tape[position]
        if type(entry) is not tuple or len(entry) != 2:
            raise ValueError(
                "Normal checkpoint replay needs an address and a noise coordinate"
            )
        address, noise = entry
        evaluator = _NormalCheckpointEvaluator(
            self.module, self.fuel, position, address, _fraction(noise)
        )
        return self._advance(evaluator, state, record=record)


def _check_normal_transition(
    owner: NamedComputation, transition: NamedComputation
) -> None:
    """Check precisely one initial Normal request and no hidden activations.

    Parameters
    ----------
    owner : NamedComputation
        The checked entry with one selected nominal Random instance.
    transition : NamedComputation
        The exact named transition called by that entry.

    Raises
    ------
    JvpUnsupported
        If a signature, request, or continuation leaves the fragment.
    """
    if (
        transition.telescope
        or transition.type.result != REAL
        or transition.type.effects != owner.type.effects
        or any(parameter.type != REAL for parameter in transition.parameters)
    ):
        raise JvpUnsupported(
            "Normal checkpoint replay needs matching scalar Random rows"
        )
    term = transition.body
    if isinstance(term, Bind):
        draw = term.first
        pending = [term.then]
    else:
        draw = term
        pending = []
    if not isinstance(draw, Perform):
        raise JvpUnsupported(
            "a Normal checkpoint transition must start with one direct draw"
        )
    _check_request(draw.request, owner.type.effects.entries[0].instance)
    while pending:
        term = pending.pop()
        if isinstance(term, Bind):
            pending.extend((term.first, term.then))
        elif isinstance(term, If):
            pending.extend((term.then, term.otherwise))
        elif not isinstance(term, Return):
            raise JvpUnsupported(
                "a Normal checkpoint continuation must use local scalar control"
            )


def exact_normal_checkpointed_gradient(
    module: QiecModule,
    computation: ComputationId,
    transition: ComputationId,
    arguments: tuple[int | Fraction, ...],
    tape: tuple[tuple[_Address, int | Fraction], ...],
    *,
    max_work: int = 65_536,
    fuel: int = 65_536,
) -> ExactCheckpointCertificate:
    """Differentiate an authored Normal transition chain at fixed base noise.

    Every source call uses the preceding state and the original shared
    arguments. Its transition starts with one direct scalar Normal draw
    and continues with local regular scalar code. Each coordinate in the
    immutable replay tape is held constant. Location and positive scale
    are recomputed from the current arguments, including the checkpointed
    state. The result differentiates that pointwise finite composition.

    The tape uses the full canonical draw addresses of the named entry
    run directly. The sweep checks the reached address on every replay.
    It keeps at most one saved state per bisection level and reverses one
    local graph at a time. The read-only input tape and the checked source
    already have one entry per step and are outside the saved-state count.

    Parameters
    ----------
    module : QiecModule
        The checked source owning both computations.
    computation, transition : ComputationId
        The iteration and its sole nominal transition.
    arguments : tuple[int or Fraction, ...]
        The initial state followed by the shared real parameters.
    tape : tuple
        One exact pair of canonical address and fixed noise per call,
        in original forward order.
    max_work : int
        The maximum number of local transition evaluations.
    fuel : int
        The reference machine step limit for each local evaluation.

    Returns
    -------
    ExactCheckpointCertificate
        The actual source identities, exact point and sweep.

    Raises
    ------
    ValueError
        If an identity, exact input, tape length or bound is malformed.
    JvpUnsupported
        If the source, a tape address or a reached operation is unsupported.
    JvpBoundaryError
        If a reached decision is not locally stable at the fixed noise.
    JvpLimit
        If the work, step or arithmetic bound is exhausted.
    """
    if type(max_work) is not int or max_work < 1:
        raise ValueError("max_work must be a positive integer")
    if type(fuel) is not int or fuel < 1:
        raise ValueError("fuel must be a positive integer")
    if type(tape) is not tuple:
        raise ValueError("Normal checkpoint replay requires an immutable tuple tape")
    registry, owner = _random_computation(module, computation, "Normal checkpoint")
    target = next((item for item in module.computations if item.id == transition), None)
    if target is None:
        raise ValueError(f"unknown Normal checkpoint transition {transition}")
    _check_normal_transition(owner, target)
    steps = _checkpoint_calls(owner, target)
    if not steps:
        raise JvpUnsupported("Normal checkpoint replay needs at least one transition")
    if len(arguments) != len(owner.parameters):
        raise ValueError("arguments must match the Normal checkpoint iteration's arity")
    if len(tape) != steps:
        raise ValueError("Normal checkpoint tape must match the checked chain length")
    if steps > max_work:
        raise JvpLimit("checkpointed gradient transition limit exhausted")
    point = tuple(map(_fraction, arguments))
    _bound(*point)
    # Every Call has the same checked callee and positional locals. The first
    # Call gives the ordinary reference machine those bindings. Its dynamic
    # address contribution is the callee and original one-based serial.
    first = owner.body.first if isinstance(owner.body, Bind) else owner.body
    assert isinstance(first, Call)
    sweep = _NormalCheckpointSweep(
        module,
        owner.with_(body=first),
        registry,
        point[0],
        point[1:],
        tape,
        fuel,
        max_work,
    )
    return ExactCheckpointCertificate(
        owner.id, target.id, point, steps, sweep.finish(steps)
    )


__all__ = [
    "ExactCheckpointCertificate",
    "ExactCheckpointedGradient",
    "exact_checkpointed_gradient",
    "exact_normal_checkpointed_gradient",
]
