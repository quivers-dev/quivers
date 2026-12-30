"""Prepared log joints: a program's scoring run compiled once per layout.

`MonadicProgram.log_joint` runs the program on the reference machine:
every call encodes nothing new (the kernel encoding is cached per
program), but it builds the run's handlers, validates their module, and
drives the machine through every request, deriving each site's dynamic
address and instantiating each handler clause as it goes. None of that
depends on the values the sites take. It depends on the program, on the
names and layouts of the values given, and on the handlers installed.

A `JointPlan` is that part done once. `prepare_joint` walks the entry
computation of the program's kernel, a chain of binds, and compiles it
to a straight-line list of instructions over numbered slots: each host
step is called through the same `_HostSteps` function the machine's
``Compute`` handler calls, each sample site is answered with its given
value and scored by its sampleable's ``log_prob`` as the machine's
observation handler does, and each ``Score.add`` is collected as the
run's accumulator collects it. The per-site densities are then summed
in the order and with the operations `TraceHandler` uses, so the joint
and its gradient are the machine's, bit for bit.

The plan is exact for the runs it describes and refuses the others. It
is prepared for one layout, the shape, dtype, and device of the input
and of every value given (`joint_signature`), and evaluating it at any
other layout raises; within a layout, the bind chain fixes the sites
reached and the order they are reached in, since the chain has no
branch. `prepare_joint` declines, naming the reason, a program whose
entry computation is not such a chain (one with a scan, whose
recursion depends on the sequence it runs over), a site that is given
no value, an input of more than one run, host data that is not a
tensor; and, checked on every call, a call made with a handler on the
stack that does more than fix sites, a program whose ``log_joint`` is overridden, and a run under
another installed evaluator. Those are evaluated on the reference
machine, or by the override.
"""

from __future__ import annotations

import operator
import sys
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING, cast

import torch

from quivers._lazy import lazy_module
from quivers._positions import evaluating
from quivers._traced import GraphCache, replay_layout
from quivers.continuous.inline import literal_dtype_for
from quivers.continuous.morphisms import ContinuousMorphism
from quivers.continuous.parameter_parts import (
    ParameterParts,
    PartsDensity,
    stack_parameters,
)
from quivers.continuous.program_steps import Draw, Let, Observe, Score
from quivers.continuous.programs import (
    GivenValue,
    MonadicProgram,
    _evaluator,
    install_evaluator,
)
from quivers.effects.base import RunContext, fixed_site_values
from quivers.effects.batching import (
    BatchingObstacle,
    UnbatchableProgramError,
    batching_obstacles,
    inner_names,
)
from quivers.effects.host_layout import (
    ValueRanges,
    _host_declarations,
    untensored_value,
)
from quivers.effects.interpreter import (
    REFERENCE_EVALUATOR,
    _canonical,
    _observations_in_visit_order,
    _cached_kernel,
    _check_sequence_layouts,
    _HostSteps,
    _ParameterizedMorphism,
    _run_slice,
    _RunAxis,
    _site_carries,
    _site_morphism,
    _split_observations,
    check_host_data,
    checked_value_ranges,
    host_value,
)
from quivers.effects.program_module import INPUT_NAME, HostStep, ProgramKernel
from quivers.effects.sites import draw_rank
from quivers.qiec.builtins import (
    COMPUTE_APPLY,
    RANDOM_SAMPLE,
    SCORE_ADD,
    occurrence_value,
)
from quivers.qiec.evaluator import (
    EvaluationError,
    RuntimeConstructor,
    RuntimeInjection,
    RuntimeTypeMismatch,
    trip_count,
)
from quivers.qiec.tensor_kernels import literal_extent
from quivers.qiec.terms import (
    Bind,
    Computation,
    Local,
    Loop,
    Perform,
    Projection,
    Return,
    SiteValue,
    TupleValue,
    Value,
    Var,
)

#: Folds a contribution into the accumulator's total, as the run's score
#: accumulator folds it.
_ADD = cast(Callable[[object, object], object], operator.add)

#: Instance-level overrides of PyTorch's registered module and tensor views.
_STATE_VIEWS = frozenset(
    (
        "modules",
        "named_modules",
        "parameters",
        "named_parameters",
        "buffers",
        "named_buffers",
    )
)

type TensorLayout = tuple[tuple[int, ...], torch.dtype, torch.device]
"""The shape, dtype, and device of one tensor."""

type JointSignature = tuple[
    TensorLayout,
    tuple[tuple[str, TensorLayout], ...],
    tuple[tuple[str, TensorLayout], ...],
]
"""The layout of a scoring call: the input's, each given value's by name in
the order given, and each fixed site's by name."""


def _layout(value: torch.Tensor) -> TensorLayout:
    """The layout of a tensor.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    TensorLayout
        Its shape, dtype, and device.
    """
    return (tuple(value.shape), value.dtype, value.device)


def joint_signature(
    x: torch.Tensor, values: Mapping[str, torch.Tensor]
) -> JointSignature:
    """The layout a prepared joint is specific to.

    Parameters
    ----------
    x : torch.Tensor
        The program input.
    values : Mapping[str, torch.Tensor]
        The site values and host data, by name.

    Returns
    -------
    JointSignature
        The input's layout, every value's, by name, in order, and that of
        every site the handlers on the stack fix.

    Raises
    ------
    TypeError
        If the input or a site value is not a tensor.
    """
    return _joint_signature(x, values, fixed_site_values() or {})


def signature_precision(
    signature: JointSignature, weights: frozenset[str]
) -> torch.dtype:
    """The working precision of a run of one layout.

    Parameters
    ----------
    signature : JointSignature
        The layout.
    weights : frozenset[str]
        The values read only as the weights of observations.

    Returns
    -------
    torch.dtype
        The promotion of the input's floating dtype with those of every
        value given, except the weights.
    """
    given, values, _ = signature
    return literal_dtype_for(
        given[1], *(layout[1] for name, layout in values if name not in weights)
    )


def _joint_signature(
    x: torch.Tensor,
    values: Mapping[str, torch.Tensor],
    fixed: Mapping[str, torch.Tensor],
) -> JointSignature:
    """Describe a scoring layout using the fixed sites already read by the caller."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(
            f"joint_signature: program input is a {type(x).__name__}, not a tensor"
        )
    entries: list[tuple[str, TensorLayout]] = []
    for name, value in values.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"joint_signature: {name!r} is a {type(value).__name__}, not a tensor"
            )
        entries.append((name, _layout(value)))
    return (
        _layout(x),
        tuple(entries),
        tuple((name, _layout(value)) for name, value in sorted(fixed.items())),
    )


def _checked(value: object, subject: str) -> object:
    """Refuse a value no host step may produce, as the machine's validator does.

    Parameters
    ----------
    value : object
        The value a host step returned or a site was answered with.
    subject : str
        What the value is, for the diagnostic.

    Returns
    -------
    object
        The value.

    Raises
    ------
    RuntimeTypeMismatch
        If the value is not a host value.
    """
    if not host_value(value):
        raise RuntimeTypeMismatch(f"{subject} is not a host value: {value!r}")
    return value


class _Evaluation:
    """The state of one evaluation of a plan.

    Parameters
    ----------
    slots : list[object]
        The value of each local, by slot; the input and the host data
        fill the first slots.
    steps : _HostSteps
        The host functions of the run.
    parameters : Callable[[str, ContinuousMorphism], dict[str, torch.Tensor]]
        Reads a draw's parameters from the run's parameter store.
    clamped : dict[str, torch.Tensor]
        Each site's given value, in the shape its morphism scores.
    fixed : dict[str, torch.Tensor]
        The value of each site an intervention fixes.
    """

    __slots__ = (
        "slots",
        "steps",
        "parameters",
        "clamped",
        "fixed",
        "events",
        "scores",
        "scored",
        "total",
        "positions",
        "extents",
    )

    def __init__(
        self,
        slots: list[object],
        steps: _HostSteps,
        parameters: Callable[[str, ContinuousMorphism], dict[str, torch.Tensor]],
        clamped: dict[str, torch.Tensor],
        fixed: dict[str, torch.Tensor],
    ) -> None:
        self.slots = slots
        self.steps = steps
        self.parameters = parameters
        self.clamped = clamped
        self.fixed = fixed
        # The trace's events in order: a site's label and its density, or
        # a let or score step and its value, each with the iteration of
        # every enclosing loop.
        self.events: list[
            tuple[str, HostStep | None, torch.Tensor | object, tuple[int, ...]]
        ] = []
        # The contributions of each score step, by the step's position.
        self.scores: dict[int, list[torch.Tensor]] = {}
        # The sites that contributed: one an intervention fixes does not.
        self.scored: set[str] = set()
        # The accumulator's running total, folded as the machine folds it.
        self.total: object = 0.0
        # The iteration each enclosing loop is at, outermost first: a
        # site's occurrence there, as the machine counts occurrences of a
        # site performed once per iteration.
        self.positions: list[int] = []
        self.extents: list[int] = []


class _Instruction(ABC):
    """One bind of the compiled chain, writing its result to a slot.

    Parameters
    ----------
    target : int
        The slot the bind's local takes.
    """

    __slots__ = ("target",)

    def __init__(self, target: int) -> None:
        self.target = target

    @abstractmethod
    def execute(self, state: _Evaluation) -> None:
        """Run the bind.

        Parameters
        ----------
        state : _Evaluation
            The evaluation.
        """


class _Compute(_Instruction):
    """A host step applied to the locals it reads.

    Parameters
    ----------
    target : int
        The slot of the step's result.
    step : HostStep
        The step.
    reads : tuple[int, ...]
        The slots of its environment tuple, in order.
    """

    __slots__ = ("step", "reads", "traced")

    def __init__(self, target: int, step: HostStep, reads: tuple[int, ...]) -> None:
        super().__init__(target)
        self.step = step
        self.reads = reads
        self.traced = step.kind in ("let", "score")

    def execute(self, state: _Evaluation) -> None:
        """Call the step's host function and bind its result.

        Parameters
        ----------
        state : _Evaluation
            The evaluation.
        """
        slots = state.slots
        argument = tuple(slots[read] for read in self.reads)
        step = self.step
        if step.kind == "draw":
            result = state.steps.draw(step, argument, state.parameters)
        else:
            result = state.steps.pure(step)(argument)
        slots[self.target] = _checked(result, f"host step {step.position}")
        if self.traced:
            state.events.append(("step", step, result, tuple(state.positions)))


class _BoundDraw:
    """A draw's morphism at its resolved input, scored as a sampleable.

    Parameters
    ----------
    morphism : ContinuousMorphism
        The morphism the site draws from.
    input : torch.Tensor | ParameterParts
        The input it is conditioned on, or the family's parameters as
        parts when the step passes them.
    parts : bool
        Whether the morphism scores parameters given as parts itself;
        otherwise parts are packed into its input.
    """

    __slots__ = ("morphism", "input", "parts")

    def __init__(
        self,
        morphism: ContinuousMorphism,
        input: torch.Tensor | ParameterParts,
        parts: bool,
    ) -> None:
        self.morphism = morphism
        self.input = input
        self.parts = parts

    @property
    def draw_rank(self) -> int:
        """The rank of one draw, as the machine's sampleable states it.

        Returns
        -------
        int
            The rank of one draw of the morphism.
        """
        return draw_rank(self.morphism)

    @property
    def rows(self) -> int:
        """How many leading axes of a draw are its rows.

        Returns
        -------
        int
            One, the batch rows, which a stacked value keeps first.
        """
        return 1

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """Score a value under the morphism at the input.

        Parameters
        ----------
        value : torch.Tensor
            The value.

        Returns
        -------
        torch.Tensor
            The log density per batch row.
        """
        given = self.input
        if isinstance(given, torch.Tensor):
            return self.morphism.log_prob(given, value)
        if self.parts:
            return cast(PartsDensity, self.morphism).log_prob_parts(given, value)
        return self.morphism.log_prob(stack_parameters(*given), value)


def _plain_draw(step: HostStep) -> bool:
    """Whether a draw step's sampleable is its morphism at its input alone.

    A draw builds its sampleable from the morphism at the resolved input,
    under the parameters the ``param`` handlers answer; an observation
    with a law, a recorded event, or weights wraps it further. Under no
    handler but those that fix sites, the parameter handlers answer each
    morphism's own parameters, no plate is subsampled, and observations
    are scored, so a step with none of the wrappers is scored by the
    morphism at its input.

    Parameters
    ----------
    step : HostStep
        A draw step.

    Returns
    -------
    bool
        Whether the step declares none of the wrappers.
    """
    spec = step.spec
    if not isinstance(spec, Draw | Observe):
        return False
    if isinstance(spec, Observe):
        return spec.law is None and spec.event is None and spec.weights is None
    return True


class _Draw(_Instruction):
    """A plain draw step: its morphism at its resolved input.

    The morphism, whether it reads parameters, and where its input comes
    from are read once when the plan is compiled. A program whose module
    for the step is replaced afterwards is served by the general host
    function, as the machine serves it.

    Parameters
    ----------
    target : int
        The slot of the sampleable.
    step : HostStep
        The step.
    reads : tuple[int, ...]
        The slots of its environment tuple, in order.
    """

    __slots__ = ("step", "reads", "spec", "program", "morphism", "learned", "parts")

    def __init__(self, target: int, step: HostStep, reads: tuple[int, ...]) -> None:
        super().__init__(target)
        spec = step.spec
        assert isinstance(spec, Draw | Observe)
        self.step = step
        self.reads = reads
        self.spec = spec
        self.program = step.program
        morphism = step.program.step_module(spec)
        assert isinstance(morphism, ContinuousMorphism)
        self.morphism = morphism
        self.learned = any(True for _ in morphism.parameters())
        self.parts = isinstance(morphism, PartsDensity)

    def execute(self, state: _Evaluation) -> None:
        """Resolve the step's input and bind the morphism at it.

        Parameters
        ----------
        state : _Evaluation
            The evaluation.
        """
        slots = state.slots
        argument = tuple(slots[read] for read in self.reads)
        step = self.step
        program = self.program
        if program.step_module(self.spec) is not self.morphism:
            slots[self.target] = _checked(
                state.steps.draw(step, argument, state.parameters),
                f"host step {step.position}",
            )
            return
        # The host values a family's parameters read are tensors: the
        # kernel checks the draw's arguments statically.
        env = cast(
            dict[str, torch.Tensor], dict(zip(step.environment, argument, strict=True))
        )
        axis = state.steps.axis
        spec = self.spec
        inp = program._input_parts(
            spec,
            env[INPUT_NAME] if spec.args is None else state.steps.x,
            env,
            lambda name: axis.carries(program, name),
        )
        if self.learned:
            assert step.site is not None
            parameterized = _ParameterizedMorphism(
                self.morphism, state.parameters(step.site, self.morphism)
            )
            slots[self.target] = _BoundDraw(parameterized, inp, False)
            return
        slots[self.target] = _BoundDraw(self.morphism, inp, self.parts)


class _Sample(_Instruction):
    """A site answered with its given value and scored.

    Parameters
    ----------
    target : int
        The slot of the site's value.
    label : str
        The site's label.
    sampleable : int
        The slot of the sampleable the site draws from.
    """

    __slots__ = ("label", "sampleable")

    def __init__(self, target: int, label: str, sampleable: int) -> None:
        super().__init__(target)
        self.label = label
        self.sampleable = sampleable

    def execute(self, state: _Evaluation) -> None:
        """Score the given value under the sampleable and bind it.

        A site an intervention fixes takes its value and scores nothing.

        Parameters
        ----------
        state : _Evaluation
            The evaluation.

        Raises
        ------
        EvaluationError
            If the site's sampleable has no ``log_prob``.
        """
        index = tuple(state.positions)
        if self.label in state.fixed:
            fixed = state.fixed[self.label]
            if index:
                fixed = occurrence_value(
                    fixed,
                    index,
                    state.slots[self.sampleable],
                    self.label,
                    "intervention",
                    extents=state.extents if index[-1] == 0 else None,
                )
            value = _checked(fixed, f"intervention {self.label!r}")
            state.steps.run.fixed.add(self.label)
            state.slots[self.target] = value
            state.events.append(
                (
                    "site",
                    None,
                    (
                        self.label,
                        torch.zeros(
                            (),
                            device=state.steps.x.device,
                            dtype=state.steps.literal_dtype,
                        ),
                    ),
                    index,
                )
            )
            return
        sampleable = state.slots[self.sampleable]
        given = state.clamped[self.label]
        if index:
            given = occurrence_value(
                given,
                index,
                sampleable,
                self.label,
                "condition",
                extents=state.extents if index[-1] == 0 else None,
            )
        value = _checked(given, f"observation {self.label!r}")
        log_prob = getattr(sampleable, "log_prob", None)
        if not callable(log_prob):
            raise EvaluationError(
                "a scored observation/replay needs a runtime sampleable with log_prob"
            )
        weight = log_prob(value)
        state.total = _ADD(state.total, weight)
        state.scored.add(self.label)
        state.slots[self.target] = value
        state.events.append(
            ("site", None, (self.label, torch.as_tensor(weight)), index)
        )


class _ScoreAdd(_Instruction):
    """A score step's weight added to the run's accumulator.

    Parameters
    ----------
    target : int
        The slot of the bind's unit result.
    weight : int
        The slot of the weight.
    position : int
        The position of the score's host step.
    """

    __slots__ = ("weight", "position")

    def __init__(self, target: int, weight: int, position: int) -> None:
        super().__init__(target)
        self.weight = weight
        self.position = position

    def execute(self, state: _Evaluation) -> None:
        """Accumulate the weight.

        Parameters
        ----------
        state : _Evaluation
            The evaluation.
        """
        weight = state.slots[self.weight]
        state.total = _ADD(state.total, weight)
        state.scores.setdefault(self.position, []).append(torch.as_tensor(weight))
        state.slots[self.target] = None


class _Loop(_Instruction):
    """A loop whose body is a compiled chain run once per iteration.

    Each iteration binds the carry and the position, runs the body's
    instructions, and takes the body's result as the next carry; the
    loop's result is the last carry. A site the body reaches is one
    stacked site, read at the iteration's entry of its given value, as
    the machine reads it.

    Parameters
    ----------
    target : int
        The slot of the loop's result.
    carry : int
        The slot of the carry binder.
    position : int
        The slot of the position binder.
    initial : int
        The slot of the initial carry.
    trips : int | tuple[int]
        The slot of the run-time trip count, or the literal extent as a
        one-tuple.
    body : tuple[_Instruction, ...]
        The body's instructions.
    result : int
        The slot of the body's result.
    """

    __slots__ = ("carry", "position", "initial", "trips", "body", "result")

    def __init__(
        self,
        target: int,
        carry: int,
        position: int,
        initial: int,
        trips: int | tuple[int],
        body: tuple[_Instruction, ...],
        result: int,
    ) -> None:
        super().__init__(target)
        self.carry = carry
        self.position = position
        self.initial = initial
        self.trips = trips
        self.body = body
        self.result = result

    def execute(self, state: _Evaluation) -> None:
        """Run the body once per iteration and bind the last carry.

        Parameters
        ----------
        state : _Evaluation
            The evaluation.

        Raises
        ------
        EvaluationError
            If the run-time trip count is not a nonnegative integer.
        """
        slots = state.slots
        if isinstance(self.trips, tuple):
            (trips,) = self.trips
        else:
            trips = trip_count(slots[self.trips])
        slots[self.carry] = slots[self.initial]
        positions = state.positions
        positions.append(0)
        state.extents.append(trips)
        body = self.body
        # The machine's positions are integer scalars, as its loops bind them.
        indices = torch.arange(trips, device=state.steps.x.device)
        for iteration in range(trips):
            positions[-1] = iteration
            slots[self.position] = indices[iteration]
            for instruction in body:
                instruction.execute(state)
            slots[self.carry] = slots[self.result]
        positions.pop()
        state.extents.pop()
        slots[self.target] = slots[self.carry]


class _Copy(_Instruction):
    """A local bound to another's value.

    Parameters
    ----------
    target : int
        The slot bound.
    source : int
        The slot read.
    """

    __slots__ = ("source",)

    def __init__(self, target: int, source: int) -> None:
        super().__init__(target)
        self.source = source

    def execute(self, state: _Evaluation) -> None:
        """Bind the value.

        Parameters
        ----------
        state : _Evaluation
            The evaluation.
        """
        state.slots[self.target] = state.slots[self.source]


class _Project(_Instruction):
    """A local bound to one component of a product.

    Parameters
    ----------
    target : int
        The slot bound.
    source : int
        The slot of the product.
    position : int
        The component.
    """

    __slots__ = ("source", "position")

    def __init__(self, target: int, source: int, position: int) -> None:
        super().__init__(target)
        self.source = source
        self.position = position

    def execute(self, state: _Evaluation) -> None:
        """Bind the component.

        Parameters
        ----------
        state : _Evaluation
            The evaluation.

        Raises
        ------
        EvaluationError
            If the value is not a product with that component.
        """
        source = state.slots[self.source]
        if not isinstance(source, tuple) or self.position >= len(source):
            raise EvaluationError(
                f"projection {self.position} from a non-product runtime value"
            )
        state.slots[self.target] = source[self.position]


class _Tuple(_Instruction):
    """A local bound to a tuple of locals.

    Parameters
    ----------
    target : int
        The slot bound.
    sources : tuple[int, ...]
        The slots of the components.
    """

    __slots__ = ("sources",)

    def __init__(self, target: int, sources: tuple[int, ...]) -> None:
        super().__init__(target)
        self.sources = sources

    def execute(self, state: _Evaluation) -> None:
        """Bind the tuple.

        Parameters
        ----------
        state : _Evaluation
            The evaluation.
        """
        state.slots[self.target] = tuple(state.slots[source] for source in self.sources)


class _Compiler:
    """Compiles a kernel's entry computation to instructions over slots.

    Parameters
    ----------
    kernel : ProgramKernel
        The program's kernel encoding.
    """

    def __init__(self, kernel: ProgramKernel) -> None:
        self.kernel = kernel
        self.slots: dict[Local, int] = {}
        self.instructions: list[_Instruction] = []
        self.labels: list[str] = []
        self.steps = {step.address: step for step in kernel.steps}

    def slot(self, local: Local) -> int:
        """A fresh slot for a local.

        Parameters
        ----------
        local : Local
            The local.

        Returns
        -------
        int
            Its slot.
        """
        index = len(self.slots)
        self.slots[local] = index
        return index

    def read(self, value: Value) -> int | None:
        """The slot a value reads, when it is a local.

        Parameters
        ----------
        value : Value
            The value.

        Returns
        -------
        int | None
            The slot of the local, or ``None`` when the value is not one
            bound earlier in the chain.
        """
        if isinstance(value, Var) and value.local in self.slots:
            return self.slots[value.local]
        return None

    def compile(self) -> str | None:
        """Compile the entry computation.

        Returns
        -------
        str | None
            ``None`` when the whole computation compiled, else why it is
            not a straight bind chain the plan can run.
        """
        entry = self.kernel.module.computations[0]
        for parameter in entry.parameters:
            self.slot(parameter)
        term: Computation = entry.body
        while isinstance(term, Bind):
            reason = self.bind(term.binder, term.first)
            if reason is not None:
                return reason
            term = term.then
        if not isinstance(term, Return):
            return f"the program's body ends in a {type(term).__name__}, not a return"
        return None

    def bind(self, binder: Local, first: Computation) -> str | None:
        """Compile one bind.

        Parameters
        ----------
        binder : Local
            The local bound.
        first : Computation
            The computation whose result it takes.

        Returns
        -------
        str | None
            ``None`` when compiled, else why it cannot be.
        """
        if isinstance(first, Return):
            return self.bind_value(binder, first.value)
        if isinstance(first, Loop):
            return self.loop(binder, first)
        if not isinstance(first, Perform):
            return f"the program performs a {type(first).__name__}"
        request = first.request
        address = str(request.origin.static_site)
        if request.operation == COMPUTE_APPLY and address in self.steps:
            step = self.steps[address]
            (environment,) = request.arguments
            if not isinstance(environment, TupleValue):
                return f"host step {step.position} reads no environment tuple"
            reads = tuple(self.read(item) for item in environment.items)
            if any(read is None for read in reads):
                return f"host step {step.position} reads a value outside the chain"
            slots = tuple(r for r in reads if r is not None)
            if step.kind == "draw" and _plain_draw(step):
                self.instructions.append(_Draw(self.slot(binder), step, slots))
            else:
                self.instructions.append(_Compute(self.slot(binder), step, slots))
            return None
        if (
            request.operation == RANDOM_SAMPLE
            and request.instance == self.kernel.random.entry.instance
        ):
            site, sampleable = request.arguments
            source = self.read(sampleable)
            if not isinstance(site, SiteValue) or source is None:
                return "a site's label or sampleable is not bound in the chain"
            self.labels.append(site.label)
            self.instructions.append(_Sample(self.slot(binder), site.label, source))
            return None
        if (
            request.operation == SCORE_ADD
            and request.instance == self.kernel.score.entry.instance
        ):
            (weight,) = request.arguments
            source = self.read(weight)
            path = request.origin.origin.structural_path
            if source is None or len(path) < 2 or not isinstance(path[1], int):
                return "a score is added from outside the chain"
            self.instructions.append(_ScoreAdd(self.slot(binder), source, path[1]))
            return None
        return f"the program performs {request.operation} outside its host steps"

    def loop(self, binder: Local, loop: Loop) -> str | None:
        """Compile a loop that carries one value and collects nothing.

        Parameters
        ----------
        binder : Local
            The local the loop's result binds.
        loop : Loop
            The loop.

        Returns
        -------
        str | None
            ``None`` when compiled, else why it cannot be.
        """
        if loop.collect:
            return "the program performs a loop that collects its results"
        if len(loop.binders) != 2:
            return "the program performs a loop over more than one carry"
        initial = self.read(loop.initial)
        if initial is None:
            return "a loop's initial carry is not bound in the chain"
        trips: int | tuple[int]
        if loop.count is not None:
            count = self.read(loop.count)
            if count is None:
                return "a loop's trip count is not bound in the chain"
            trips = count
        else:
            assert loop.extent is not None
            extent = literal_extent(loop.extent)
            if extent is None:
                return "a loop's extent is not a literal"
            trips = (extent,)
        carry_local, position_local = loop.binders
        carry = self.slot(carry_local)
        position = self.slot(position_local)
        outer = self.instructions
        self.instructions = []
        try:
            term: Computation = loop.body
            while isinstance(term, Bind):
                reason = self.bind(term.binder, term.first)
                if reason is not None:
                    return reason
                term = term.then
            if not isinstance(term, Return):
                return f"a loop's body ends in a {type(term).__name__}, not a return"
            result = self.read(term.value)
            if result is None:
                result_local = Local(
                    name=f"{carry_local.name}$next", type=carry_local.type
                )
                reason = self.bind_value(result_local, term.value)
                if reason is not None:
                    return reason
                result = self.slots[result_local]
            body = tuple(self.instructions)
        finally:
            self.instructions = outer
        self.instructions.append(
            _Loop(self.slot(binder), carry, position, initial, trips, body, result)
        )
        return None

    def bind_value(self, binder: Local, value: Value) -> str | None:
        """Compile a bind of a value.

        Parameters
        ----------
        binder : Local
            The local bound.
        value : Value
            The value: a local, a projection of one, or a tuple of them.

        Returns
        -------
        str | None
            ``None`` when compiled, else why it cannot be.
        """
        if isinstance(value, Var):
            source = self.read(value)
            if source is None:
                return f"{binder.name!r} binds a value outside the chain"
            self.instructions.append(_Copy(self.slot(binder), source))
            return None
        if isinstance(value, Projection):
            source = self.read(value.value)
            if source is None:
                return f"{binder.name!r} projects a value outside the chain"
            self.instructions.append(
                _Project(self.slot(binder), source, value.position)
            )
            return None
        if isinstance(value, TupleValue):
            sources = tuple(self.read(item) for item in value.items)
            if any(source is None for source in sources):
                return f"{binder.name!r} pairs a value outside the chain"
            self.instructions.append(
                _Tuple(self.slot(binder), tuple(s for s in sources if s is not None))
            )
            return None
        return f"{binder.name!r} binds a {type(value).__name__}"


class JointPlan:
    """A program's log joint, compiled once for one layout of its values.

    Built by `prepare_joint`; `evaluate` scores the program at values of
    the layout it was prepared for, with the operations
    `MonadicProgram.log_joint` performs, in the same order.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    kernel : ProgramKernel
        Its kernel encoding at the host data given.
    instructions : Sequence[_Instruction]
        The compiled bind chain.
    slots : int
        How many locals the chain binds, its parameters included.
    signature : JointSignature
        The layout prepared for.
    sites : tuple[str, ...]
        The labels of the given site values, in the order given.
    supplied : tuple[str, ...]
        The names of the given values standing in for let bindings.
    axis : _RunAxis
        The classification of the run's bindings before it runs.
    ranges : ValueRanges
        The integers the host data of the layout may hold.
    """

    def __init__(
        self,
        program: MonadicProgram,
        kernel: ProgramKernel,
        instructions: Sequence[_Instruction],
        slots: int,
        signature: JointSignature,
        sites: tuple[str, ...],
        supplied: tuple[str, ...],
        axis: _RunAxis,
        ranges: ValueRanges,
    ) -> None:
        self._program = program
        self.ranges = ranges
        self._kernel = kernel
        self._instructions = tuple(instructions)
        self._slots = slots
        self._signature = signature
        self._literal_dtype = signature_precision(signature, kernel.weights)
        self._value_names = tuple(name for name, _ in signature[1])
        self._fixed_names = tuple(name for name, _ in signature[2])
        self._sites = sites
        self._supplied = supplied
        self._axis = axis

    @property
    def signature(self) -> JointSignature:
        """The layout of the input and values the plan scores."""
        return self._signature

    def state(self) -> tuple[int, ...]:
        """The identity of every module, parameter and buffer the program holds.

        A traced graph of the plan holds the program's modules and tensors
        by reference; this stamp, in the graph's key, sends a run after
        any of them is replaced to a graph of its own.

        Returns
        -------
        tuple[int, ...]
            The ids of the program's modules, then of its parameters and
            buffers, in traversal order.
        """
        program = self._program
        if type(program) is MonadicProgram and vars(program).keys().isdisjoint(
            _STATE_VIEWS
        ):
            modules: dict[int, None] = {}
            parameters: dict[int, None] = {}
            buffers: dict[int, None] = {}
            pending: list[torch.nn.Module | None] = [program]
            standard_named_modules = torch.nn.Module.named_modules
            standard_access = torch.nn.Module.__getattribute__
            while pending:
                module = pending.pop()
                identity = id(module)
                if module is None or identity in modules:
                    continue
                attributes = vars(module)
                kind = type(module)
                if (
                    kind.named_modules is not standard_named_modules
                    or kind.__getattribute__ is not standard_access
                    or "named_modules" in attributes
                ):
                    break
                modules[identity] = None
                for parameter in attributes["_parameters"].values():
                    if parameter is not None:
                        parameters[id(parameter)] = None
                for buffer in attributes["_buffers"].values():
                    if buffer is not None:
                        buffers[id(buffer)] = None
                if children := attributes["_modules"]:
                    pending.extend(reversed(children.values()))
            else:
                return (*modules, *parameters, *buffers)
        return (
            *(id(module) for module in program.modules()),
            *(id(tensor) for tensor in program.parameters()),
            *(id(tensor) for tensor in program.buffers()),
        )

    def _flat_score(self, x: torch.Tensor, *tensors: torch.Tensor) -> torch.Tensor:
        """Score the prepared layout from its tensors in signature order.

        Parameters
        ----------
        x : torch.Tensor
            The program input.
        *tensors : torch.Tensor
            The site values and host data, followed by the fixed sites.

        Returns
        -------
        torch.Tensor
            The joint log density for each input run.
        """
        count = len(self._value_names)
        values = dict(zip(self._value_names, tensors[:count], strict=True))
        fixed = dict(zip(self._fixed_names, tensors[count:], strict=True))
        return self.score(x, values, fixed)[1]

    def evaluate(
        self, x: torch.Tensor, values: Mapping[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Score the program at values of the prepared layout.

        Parameters
        ----------
        x : torch.Tensor
            The program input, one run.
        values : Mapping[str, torch.Tensor]
            A value for every site and host datum, by name, of the layout
            prepared for.

        Returns
        -------
        tuple[dict[str, torch.Tensor], torch.Tensor]
            The density of each site and each let or score binding, by
            label, in the order the run reaches them, each of shape
            ``(1,)``, as `quivers.inference.trace.trace` records them;
            and their sum, the joint of the run, of shape ``(1,)``, as
            `MonadicProgram.log_joint` returns it.

        Raises
        ------
        ValueError
            If the input or a value is not of the prepared layout, or the
            program is not scored by the reference machine now under no
            handler but those that fix sites (another handler is on the
            stack, its ``log_joint`` is overridden, or another evaluator
            is installed).
        Exception
            Any error a host step or a site's density raises.
        """
        if joint_signature(x, values) != self._signature:
            raise ValueError(
                "JointPlan.evaluate: the input and values are not of the layout "
                "the plan was prepared for"
            )
        reason = _machine_obstacle(self._program)
        if reason is not None:
            raise ValueError(
                f"JointPlan.evaluate: {reason}; the plan reproduces the reference "
                "machine under no handler but those that fix sites"
            )
        return self.score(x, values)

    def score(
        self,
        x: torch.Tensor,
        values: Mapping[str, torch.Tensor],
        fixed: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Score values the caller has checked are of the prepared layout.

        `evaluate` without its checks, for a caller that has already
        matched the layout and found no handler but those that fix sites
        on the stack, as the compiled evaluator has.

        Parameters
        ----------
        x : torch.Tensor
            The program input, one run.
        values : Mapping[str, torch.Tensor]
            A value for every site and host datum, by name, of the layout
            prepared for.
        fixed : Mapping[str, torch.Tensor] | None
            The value of each site the handlers on the stack fix, or
            ``None`` to read them from the stack.

        Returns
        -------
        tuple[dict[str, torch.Tensor], torch.Tensor]
            As `evaluate` returns them.

        Raises
        ------
        Exception
            Any error a host step or a site's density raises.
        """
        if fixed is None:
            fixed = fixed_site_values() or {}
        kernel = self._kernel
        run_sites = _observations_in_visit_order(
            kernel,
            {
                label: _run_slice(kernel, label, values[label], 1, 0)
                for label in self._sites
            },
        )
        axis = self._axis.copy()
        run = RunContext(
            kernel=kernel,
            validator=host_value,
            observations=dict(run_sites),
            supplied={name: values[name] for name in self._supplied},
            literal_dtype=self._literal_dtype,
            run_index=0,
            runs=1,
            slice_value=lambda label, value: _run_slice(kernel, label, value, 1, 0),
            carries_run_axis=axis.carries,
            site_carries_run_axis=axis.site,
        )

        def parameters(
            site: str, morphism: ContinuousMorphism
        ) -> dict[str, torch.Tensor]:
            """Read a draw's parameters, as the run's parameter store holds them.

            With no handler but those that fix sites, the store holds each
            site's morphism's own parameters, so they are read from the
            morphism when the site asks for them.

            Parameters
            ----------
            site : str
                The site the morphism draws at.
            morphism : ContinuousMorphism
                The morphism.

            Returns
            -------
            dict[str, torch.Tensor]
                Its parameters, by its own names.
            """
            store = run.parameters
            for name, parameter in morphism.named_parameters():
                store[f"{site}.{name}"] = parameter
            return {
                name: _parameter(store, f"{site}.{name}")
                for name, _ in morphism.named_parameters()
            }

        slots: list[object] = [None] * self._slots
        slots[0] = x
        for index, name in enumerate(kernel.data, start=1):
            slots[index] = run_sites.get(name, values[name])
        state = _Evaluation(
            slots,
            _HostSteps(run, x, axis),
            parameters,
            {
                label: _canonical(_site_morphism(kernel, label), value)
                for label, value in run_sites.items()
            },
            {
                label: _run_slice(kernel, label, value, 1, 0)
                for label, value in fixed.items()
            },
        )
        for instruction in self._instructions:
            instruction.execute(state)
        return self._densities(state, x.device)

    def _densities(
        self, state: _Evaluation, device: torch.device
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Gather the run's densities as `TraceHandler` gathers a trace's.

        Parameters
        ----------
        state : _Evaluation
            The completed evaluation.
        device : torch.device
            The device the joint's accumulator seeds on.

        Returns
        -------
        tuple[dict[str, torch.Tensor], torch.Tensor]
            Each binding's density, shape ``(1,)``, and their sum.
        """
        densities: dict[str, torch.Tensor] = {}
        # The entries that contributed to the run's accumulator. A step that
        # did not has no density: its entry is a zero, no term of the total.
        scored = set(state.scored)
        for kind, step, payload, _index in state.events:
            if kind == "site":
                assert isinstance(payload, tuple)
                label, weight = payload
                # A stacked site's density sums its occurrences', in order.
                earlier = densities.get(label)
                densities[label] = weight if earlier is None else earlier + weight
                continue
            assert step is not None and isinstance(step.spec, Let | Score)
            if step.kind != "score" and isinstance(
                payload, tuple | list | RuntimeConstructor | RuntimeInjection
            ):
                # As `TraceHandler` records them: a let binding a product, a
                # collection of values, or an element of a family or a sum
                # contributes no density.
                continue
            assert isinstance(payload, torch.Tensor)
            contributions = state.scores.get(step.position, [])
            if contributions:
                density = contributions[0]
                for item in contributions[1:]:
                    density = density + item
                scored.add(step.spec.name)
            else:
                density = (
                    torch.zeros_like(payload)
                    if step.kind == "score"
                    else torch.zeros(
                        (), device=payload.device, dtype=state.steps.literal_dtype
                    )
                )
                scored.discard(step.spec.name)
            densities[step.spec.name] = density
        # A density of one entry is its own sum, and the first addend of the
        # total is its own sum with zero: both are read as they are, which
        # leaves every value and derivative exactly as `TraceHandler`'s sums
        # give them.
        per_run = {
            label: (density if density.numel() == 1 else density.sum()).reshape(1)
            for label, density in densities.items()
        }
        addends = (density for label, density in per_run.items() if label in scored)
        total = next(addends, None)
        if total is None:
            return per_run, torch.zeros(
                1, device=device, dtype=state.steps.literal_dtype
            )
        # The first density already fixes a working precision. Adding an
        # ambient default-precision zero here can widen a float32 run.
        for density in addends:
            total = total + density
        return per_run, total


def _parameter(store: Mapping[str, torch.Tensor], name: str) -> torch.Tensor:
    """A parameter from the run's store, as the parameter handler answers.

    Parameters
    ----------
    store : Mapping[str, torch.Tensor]
        The store, by qualified name.
    name : str
        The qualified name.

    Returns
    -------
    torch.Tensor
        The parameter.

    Raises
    ------
    RuntimeTypeMismatch
        If the stored value is not a host value.
    """
    value = store[name]
    _checked(value, f"parameter {name!r}")
    return value


def _has_custom_joint(program: MonadicProgram) -> bool:
    """Detect a joint override without executing the program or its callback.

    Parameters
    ----------
    program : MonadicProgram
        Native program inspected by prepared scoring or factor decomposition.

    Returns
    -------
    bool
        Whether an instance or subclass overrides the canonical joint method.
    """
    return program.overrides_joint()


def _machine_obstacle(program: MonadicProgram) -> str | None:
    """Why the program's log joint is not the reference machine's, now.

    A prepared joint reproduces `MonadicProgram.log_joint` on the
    reference machine with no handler installed but those that fix sites.
    It does not describe a call made while another handler is on the
    stack, a program whose
    ``log_joint`` is overridden (by a subclass, or on the instance), or
    a run under another installed evaluator. Each of these can change
    between calls, so it is checked on every call.

    Parameters
    ----------
    program : MonadicProgram
        The program.

    Returns
    -------
    str | None
        The reason, or ``None`` when the reference machine scores the
        program under no handler but those that fix sites.
    """
    if fixed_site_values() is None:
        return "handlers are on the stack"
    return _program_obstacle(program)


def _program_obstacle(program: MonadicProgram) -> str | None:
    """Check the model and evaluator after checking the handler stack."""
    if not isinstance(program, MonadicProgram):
        return f"the model is a {type(program).__name__}, not a MonadicProgram"
    if program.no_steps is not None:
        return program.no_steps
    if _has_custom_joint(program):
        return "the program's log_joint is overridden"
    if _evaluator() is not COMPILED_EVALUATOR:
        return "another evaluator is installed"
    return None


def joint_obstacle(model: torch.nn.Module) -> str | None:
    """Why a model's log joint cannot be evaluated at many parameter values.

    Parameters
    ----------
    model : torch.nn.Module
        The model, all of whose sites are given values.

    Returns
    -------
    str | None
        The reason, or ``None`` for a program whose every step declares
        that it can.
    """
    if not isinstance(model, MonadicProgram):
        return f"the model is a {type(model).__name__}, not a MonadicProgram"
    reason = _machine_obstacle(model)
    if reason is not None:
        return reason
    obstacles = batching_obstacles(model, inner_names(model), ())
    if not obstacles:
        return None
    return "; ".join(f"{item.step}: {item.reason}" for item in obstacles)


def require_own_joint(program: MonadicProgram) -> None:
    """Refuse to score at many positions a joint that is not the steps' alone.

    Parameters
    ----------
    program : MonadicProgram
        The program.

    Raises
    ------
    UnbatchableProgramError
        If the program's joint is not the one its steps define under the
        reference evaluator with no handler but those that fix sites.
    """
    reason = _machine_obstacle(program)
    if reason is not None:
        raise UnbatchableProgramError(
            (BatchingObstacle(step="the program", reason=reason),)
        )


def require_batchable(
    program: MonadicProgram, latents: Collection[str], given: Collection[str]
) -> None:
    """Refuse a program that cannot be scored at many positions.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    latents : Collection[str]
        The sites whose values the position gives.
    given : Collection[str]
        The sites and host data whose values every position shares.

    Raises
    ------
    UnbatchableProgramError
        If a step does not declare that it can be evaluated at many
        positions, or the program's joint is not the one its steps
        define under the reference evaluator with no handler but those
        that fix sites.
    """
    require_own_joint(program)
    obstacles = batching_obstacles(
        program, latents, {*given, *(fixed_site_values() or {})}
    )
    if obstacles:
        raise UnbatchableProgramError(obstacles)


def prepare_joint(
    program: MonadicProgram,
    x: torch.Tensor,
    values: Mapping[str, torch.Tensor],
) -> JointPlan | str:
    """Compile a program's log joint for the layout of given values.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        The program input.
    values : Mapping[str, torch.Tensor]
        Values of the layout to prepare for: a value for every site the
        program reaches, and its host data, by name.

    Returns
    -------
    JointPlan | str
        The plan, or why the program at these values is scored on the
        reference machine instead: an input of more than one run, a
        value that is not a tensor, a handler on the stack that does more
        than fix sites, a site given no value, or an entry computation that
        is not a bind chain of host steps, requests, and loops of such
        chains.

    Raises
    ------
    ValueError
        If the values are refused as `MonadicProgram.log_joint` refuses
        them: host data of the wrong shape, or a value under a name the
        program computes.
    TypeError
        If host data has the wrong element type.
    """
    if x.dim() and int(x.shape[0]) != 1:
        return f"the input has {int(x.shape[0])} runs"
    reason = untensored_value(program, values)
    if reason is not None:
        return reason
    reason = _machine_obstacle(program)
    if reason is not None:
        return reason
    sites, supplied, data = _split_observations(program, values)
    per_run_data, ranges = checked_value_ranges(
        program, data, runs=1 if x.dim() else None
    )
    kernel = _cached_kernel(program, tuple(sorted(data)))
    _check_sequence_layouts(kernel, values)
    compiler = _Compiler(kernel)
    reason = compiler.compile()
    if reason is not None:
        return reason
    fixed = fixed_site_values() or {}
    missing = sorted(
        label for label in compiler.labels if label not in sites and label not in fixed
    )
    if missing:
        return f"the sites {missing} are given no value"
    axis = _RunAxis(program, {name: per_run_data.get(name, False) for name in data})
    for label, value in sites.items():
        axis.given(
            program,
            label,
            _site_carries(kernel, label, _run_slice(kernel, label, value, 1, 0)),
        )
    return JointPlan(
        program,
        kernel,
        compiler.instructions,
        len(compiler.slots),
        joint_signature(x, values),
        tuple(sites),
        tuple(supplied),
        axis,
        ranges,
    )


class JointPlans:
    """The plans of one program at one input, one per layout of the values.

    A consumer that scores the same program at many values of a few
    layouts, an MCMC potential for instance, holds one: each layout is
    prepared the first time it is scored, and the reason a layout cannot
    be prepared is kept with it, so the decision is made once. The host
    data are checked at their types with the layout, so a consumer gives
    the same data at every value of the sites.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        The input every evaluation runs the program on.
    """

    def __init__(self, program: MonadicProgram, x: torch.Tensor) -> None:
        self._program = program
        self._x = x
        self._plans: dict[JointSignature, JointPlan | str] = {}

    def __getstate__(self) -> dict[str, MonadicProgram | torch.Tensor]:
        """The state a copy or a pickle keeps: the program and the input.

        A plan holds the identities of the program it was prepared for,
        so a copy prepares its own.

        Returns
        -------
        dict[str, MonadicProgram | torch.Tensor]
            The program and the input.
        """
        return {"program": self._program, "x": self._x}

    def __setstate__(self, state: dict[str, MonadicProgram | torch.Tensor]) -> None:
        """Restore `__getstate__`'s state, with no layout prepared.

        Parameters
        ----------
        state : dict[str, MonadicProgram | torch.Tensor]
            The program and the input.
        """
        program = state["program"]
        x = state["x"]
        assert isinstance(program, MonadicProgram) and isinstance(x, torch.Tensor)
        self._program = program
        self._x = x
        self._plans = {}

    @property
    def prepared(self) -> int:
        """How many layouts have been prepared or declined so far."""
        return len(self._plans)

    def plan(self, values: Mapping[str, torch.Tensor]) -> JointPlan | str:
        """The plan for the layout of given values.

        Parameters
        ----------
        values : Mapping[str, torch.Tensor]
            A value for every site and host datum, by name.

        Returns
        -------
        JointPlan | str
            The layout's plan, prepared on first use; or why values of
            this layout, or any call made while a handler on the stack
            does more than fix sites, are scored on the reference machine.

        Raises
        ------
        ValueError
            If the values are refused as `prepare_joint` refuses them.
        TypeError
            If host data has the wrong element type.
        """
        reason = _machine_obstacle(self._program)
        if reason is not None:
            return reason
        reason = untensored_value(self._program, values)
        if reason is not None:
            return reason
        signature = joint_signature(self._x, values)
        plan = self._plans.get(signature)
        if plan is None:
            plan = prepare_joint(self._program, self._x, values)
            self._plans[signature] = plan
        return plan

    def log_joint(self, values: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """The program's joint log density at given values.

        Parameters
        ----------
        values : Mapping[str, torch.Tensor]
            A value for every site and host datum, by name.

        Returns
        -------
        torch.Tensor
            `MonadicProgram.log_joint` at the input and ``values``, shape
            ``(1,)``: the layout's plan evaluated, or the program run on
            the reference machine for a layout no plan describes.

        Raises
        ------
        Exception
            Any error ``log_joint`` raises at these values.
        """
        plan = self.plan(values)
        if isinstance(plan, JointPlan):
            return plan.evaluate(self._x, values)[1]
        return self._program.log_joint(self._x, dict(values))


#: The most layouts of one program the compiled evaluator keeps prepared;
#: past it the least recently scored layout is dropped.
LAYOUTS_PER_PROGRAM = 16


class _ReplayLayout:
    """The latest prepared graph layout, with no values held across calls."""

    def __init__(
        self, signature: JointSignature, tensors: tuple[torch.Tensor, ...]
    ) -> None:
        self.names = tuple(name for name, _ in signature[1])
        layouts = (signature[0], *(layout for _, layout in signature[1]))
        replay = tuple(map(replay_layout, tensors))
        self.layouts = tuple(zip(layouts, replay, strict=True))
        self.key = (torch.is_grad_enabled(), torch.get_default_dtype(), replay)

    def arguments(
        self, x: torch.Tensor, values: Mapping[str, object]
    ) -> tuple[torch.Tensor, ...] | None:
        """Return the live tensors when each still matches the graph layout."""
        if (
            tuple(values) != self.names
            or torch.is_grad_enabled() != self.key[0]
            or torch.get_default_dtype() != self.key[1]
        ):
            return None
        tensors = (x, *values.values())
        for value, layout in zip(tensors, self.layouts, strict=True):
            (shape, dtype, device), (stride, requires_grad) = layout
            if (
                type(value) is not torch.Tensor
                or value.layout != torch.strided
                or value.shape != shape
                or value.dtype != dtype
                or value.device != device
                or value.stride() != stride
                or value.requires_grad != requires_grad
            ):
                return None
        return cast(tuple[torch.Tensor, ...], tensors)


class _JointReplay(_ReplayLayout):
    """A tensor layout already admitted by the program's host declarations."""

    def __init__(self, plan: JointPlan, tensors: tuple[torch.Tensor, ...]) -> None:
        super().__init__(plan.signature, tensors)
        self.plan = plan


class _PreparedJointPlans(dict[JointSignature, JointPlan | str]):
    """The most recent layout is checked directly before rebuilding a key."""

    def __init__(self, program: MonadicProgram) -> None:
        super().__init__()
        self.declarations = _host_declarations(program)
        self.replay: _JointReplay | None = None


_PREPARED: weakref.WeakKeyDictionary[MonadicProgram, _PreparedJointPlans] = (
    weakref.WeakKeyDictionary()
)
"""The plans the compiled evaluator prepared, by program and layout, with
the reason a layout is scored on the reference machine in place of a plan."""


def _named_values(
    program: MonadicProgram, intermediates: Mapping[str, torch.Tensor]
) -> Mapping[str, torch.Tensor]:
    """The values of a scoring call, a return label read as its variable.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    intermediates : Mapping[str, torch.Tensor]
        The values given, by variable name or return label.

    Returns
    -------
    Mapping[str, torch.Tensor]
        The values, with each return variable given under its label also
        given under its name.
    """
    if not program._return_labels:
        return intermediates
    values = None
    for label, name in zip(program._return_labels, program._return_vars, strict=True):
        given = intermediates if values is None else values
        if label in given and name not in given:
            if values is None:
                values = dict(intermediates)
            values[name] = values[label]
    return intermediates if values is None else values


def recheck_host_data(
    program: MonadicProgram,
    x: torch.Tensor,
    values: Mapping[str, torch.Tensor],
    ranges: ValueRanges,
) -> None:
    """Hold the host data of one run to the checks their layout does not settle.

    A plan is kept for a layout, and the values its layout was checked at
    are not the ones a later call gives.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        The program input, one run.
    values : Mapping[str, torch.Tensor]
        The values given at sites and the host data, by name, of a layout
        already checked.
    ranges : ValueRanges
        The integers the layout's host data may hold.

    Raises
    ------
    ValueError, ExecutionFailure
        If `check_host_data` refuses a datum.
    """
    if not ranges.hold(values):
        _, _, data = _split_observations(program, values)
        check_host_data(program, data, runs=1 if x.dim() else None)


def compiled_joint(
    program: MonadicProgram, x: torch.Tensor, values: Mapping[str, torch.Tensor]
) -> JointPlan | str:
    """The compiled evaluator's plan for a scoring call.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        The program input.
    values : Mapping[str, torch.Tensor]
        The values given, return labels already read as their variables.

    Returns
    -------
    JointPlan | str
        The plan of the call's layout, prepared on first use and kept;
        or why the call is scored on the reference machine.

    Raises
    ------
    ValueError
        If the values are refused as `prepare_joint` refuses them.
    TypeError
        If host data has the wrong element type.
    """
    return _scoring_plan(program, x, values, fixed_site_values())


def _scoring_plan(
    program: MonadicProgram,
    x: torch.Tensor,
    values: Mapping[str, torch.Tensor],
    fixed: Mapping[str, torch.Tensor] | None,
) -> JointPlan | str:
    """Find a plan with the same fixed sites its replay will use."""
    if fixed is None:
        return "handlers are on the stack"
    reason = _program_obstacle(program) or untensored_value(program, values)
    if reason is not None:
        return reason
    try:
        signature = _joint_signature(x, values, fixed)
    except TypeError as error:
        return str(error).removeprefix("joint_signature: ")
    prepared = _PREPARED.get(program)
    if prepared is None or not prepared.declarations.describe(program):
        prepared = _PreparedJointPlans(program)
        _PREPARED[program] = prepared
    plan = prepared.pop(signature, None)
    if prepared.replay is not None and prepared.replay.plan is not plan:
        prepared.replay = None
    if plan is None:
        plan = prepare_joint(program, x, values)
        if len(prepared) >= LAYOUTS_PER_PROGRAM:
            del prepared[next(iter(prepared))]
    elif isinstance(plan, JointPlan):
        recheck_host_data(program, x, values, plan.ranges)
    prepared[signature] = plan
    return plan


class _CompiledEvaluator:
    """The evaluator programs run through: compiled plans, else the machine.

    A scoring call whose layout `prepare_joint` compiles is evaluated by
    the layout's plan, which reproduces the reference machine's joint and
    gradient exactly; any other call, and every forward run, runs on the
    reference machine under the handler stack.
    """

    def sample_program(
        self,
        program: MonadicProgram,
        x: torch.Tensor,
        sample_shape: torch.Size,
        observations: Mapping[str, GivenValue] | None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Run the program forward by its layout's forward plan, or on the machine.

        The forward plans live in `quivers.effects.forward_plan`, which
        builds on this module's compiler and is reached by name, as
        programs reach this evaluator.

        Parameters
        ----------
        program : MonadicProgram
            The program.
        x : torch.Tensor
            Program input.
        sample_shape : torch.Size
            Leading sample dimensions.
        observations : Mapping[str, GivenValue] or None
            Values to clamp observed variables to, and host data.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor]
            The program's return value.
        """
        forward = sys.modules.get(_FORWARD_MODULE)
        if forward is None or getattr(forward.__spec__, "_initializing", False):
            return forward_plan.sample_program(program, x, sample_shape, observations)
        return forward.sample_program(program, x, sample_shape, observations)

    def log_joint(
        self,
        program: MonadicProgram,
        x: torch.Tensor,
        intermediates: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Score the program by its layout's plan, or on the machine.

        Parameters
        ----------
        program : MonadicProgram
            The program.
        x : torch.Tensor
            Program input.
        intermediates : Mapping[str, torch.Tensor]
            A value for every draw, and host data.

        Returns
        -------
        torch.Tensor
            The joint log density of each run, shape ``(B,)``.
        """
        values = _named_values(program, intermediates)
        fixed = fixed_site_values()
        if fixed is None:
            return REFERENCE_EVALUATOR.log_joint(program, x, values)
        if not fixed and type(values) is dict and not evaluating():
            prepared = _PREPARED.get(program)
            if (
                prepared is not None
                and (replay := prepared.replay) is not None
                and prepared.declarations.describe(program)
                and _program_obstacle(program) is None
            ):
                tensors = replay.arguments(x, values)
                if tensors is not None:
                    plan = replay.plan
                    recheck_host_data(program, x, values, plan.ranges)
                    return _JOINT_GRAPHS.call_flat(
                        plan, (*replay.key, plan.state()), plan._flat_score, tensors
                    )
        plan = _scoring_plan(program, x, values, fixed)
        if not isinstance(plan, JointPlan):
            return REFERENCE_EVALUATOR.log_joint(program, x, values)
        if evaluating():
            # Values carry a position axis the graph's guards cannot read.
            return plan.score(x, values, fixed)[1]
        tensors = (x, *values.values(), *(fixed[name] for name in plan._fixed_names))
        # The plan's signature already fixes the names, shapes, dtypes,
        # and devices. Strides, gradients, and program state can vary.
        key = (
            torch.is_grad_enabled(),
            torch.get_default_dtype(),
            tuple(map(replay_layout, tensors)),
            plan.state(),
        )
        if (
            not fixed
            and type(values) is dict
            and all(
                type(value) is torch.Tensor and value.layout == torch.strided
                for value in tensors
            )
        ):
            prepared = _PREPARED.get(program)
            if prepared is not None and next(reversed(prepared.values()), None) is plan:
                prepared.replay = _JointReplay(plan, tensors)
        return _JOINT_GRAPHS.call_flat(plan, key, plan._flat_score, tensors)


#: The traced graph of each plan's scoring run, by layout and program state.
_JOINT_GRAPHS = GraphCache()


_FORWARD_MODULE = "quivers.effects.forward_plan"
"""The module of the forward plans, which imports this one."""

if TYPE_CHECKING:
    from quivers.effects import forward_plan
else:
    forward_plan = lazy_module(_FORWARD_MODULE)


#: The evaluator every program runs through once this module is imported.
COMPILED_EVALUATOR = _CompiledEvaluator()

install_evaluator(COMPILED_EVALUATOR)

__all__: list[str] = []
