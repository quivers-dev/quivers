"""Prepared forward runs: a program's sampling run compiled once per layout.

`MonadicProgram.rsample` runs the program forward on the reference
machine, which builds the run's handlers, validates their module, and
drives the machine through every request on every call. As for scoring
(`quivers.effects.joint_plan`), none of that depends on the values the
sites take; it depends on the program, on the layouts of the input and
the values given, and on the handlers installed.

A `ForwardPlan` is that part done once. `prepare_forward` compiles the
entry computation of the program's kernel, a chain of binds, with the
compiler the joint plans use, and answers each sample site as the
machine's handlers answer it in a forward run: a site an intervention
fixes takes the fixed value and scores nothing; a site given a value
takes it and scores it, so a value outside the family's support is
refused as the machine's condition handler refuses it; every other site
is drawn from its sampleable's reparameterized draw, exactly the draw
the machine's draw handler makes. Host steps run through the same
functions the machine calls, so a run of a plan consumes the random
stream in the machine's order and returns the machine's value bit for
bit.

The first run of a layout also scores each value it draws, as the
machine's draw handler does, from a copy of the random state: a draw
whose layout its family's density refuses is refused on that call, and
the runs that follow skip the scores, whose outcome the layout fixes.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Mapping
from typing import cast

import torch

from quivers._positions import evaluating, map_runs
from quivers._traced import GraphCache, replay_layout, tensor_layout
from quivers.continuous.morphisms import ContinuousMorphism
from quivers.continuous.parameter_parts import (
    PartsScoring,
    stack_parameters,
)
from quivers.continuous.program_steps import Observe
from quivers.continuous.programs import GivenValue, MonadicProgram
from quivers.effects.base import RunContext, _handler_stack, fixed_site_values
from quivers.effects.host_layout import ValueRanges, untensored_value
from quivers.effects.interpreter import (
    REFERENCE_EVALUATOR,
    _canonical,
    _observations_in_visit_order,
    _cached_kernel,
    _check_sequence_layouts,
    _given_per_run,
    _HostSteps,
    _run_slice,
    _RunAxis,
    _site_carries,
    _site_morphism,
    _split_observations,
    checked_value_ranges,
    host_value,
    values_per_run,
)
from quivers.effects.joint_plan import (
    JointSignature,
    _BoundDraw,
    _checked,
    _Compiler,
    _Compute,
    _Draw,
    _Evaluation,
    _Instruction,
    _joint_signature,
    _machine_obstacle,
    _parameter,
    _program_obstacle,
    _Sample,
    joint_signature,
    recheck_host_data,
)
from quivers.effects.sites import TorchSampleable
from quivers.effects.trace_handler import stacked_occurrences
from quivers.qiec.builtins import occurrence_value
from quivers.qiec.evaluator import EvaluationError
from quivers.effects.program_module import ProgramKernel
from quivers.qiec.terms import (
    Bind,
    Computation,
    Local,
    Projection,
    Return,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.host_values import host_observations
from quivers.qiec.types import TypeExpr

type ForwardSignature = tuple[JointSignature, tuple[int, ...]]
"""The layout of a forward call: the joint layout of the input and the
values given, and the sample shape."""

type ForwardOutput = torch.Tensor | dict[str, torch.Tensor]
"""A program's return value: one tensor, or tensors by return label."""

type ForwardValues = tuple[
    ForwardOutput, dict[str, torch.Tensor], dict[str, torch.Tensor]
]
"""What a forward run gives: its output, the value of every site and let
binding by label, and the log density of every given site's value."""

type MappedValues = tuple[
    ForwardOutput,
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, bool],
]
"""What many mapped forward runs give: the output of every run, every
sample site's value and every let binding's value by label, the log
density of every given site's value, and whether one run's value of each
site and binding leads with the run axis of length one."""


class _ForwardEvaluation(_Evaluation):
    """The state of one forward run of a plan.

    Parameters
    ----------
    slots : list[object]
        The value of each local, by slot.
    steps : _HostSteps
        The host functions of the run.
    parameters : Callable[[str, ContinuousMorphism], dict[str, torch.Tensor]]
        Reads a draw's parameters from the run's parameter store.
    clamped : dict[str, torch.Tensor]
        Each site's given value, in the shape its morphism scores.
    fixed : dict[str, torch.Tensor]
        The value of each site an intervention fixes.
    score_draws : bool
        Whether each drawn value is scored under its sampleable, as the
        machine's draw handler scores it.
    """

    __slots__ = ("sites", "densities", "score_draws", "occurrences")

    def __init__(
        self,
        slots: list[object],
        steps: _HostSteps,
        parameters: Callable[[str, ContinuousMorphism], dict[str, torch.Tensor]],
        clamped: dict[str, torch.Tensor],
        fixed: dict[str, torch.Tensor],
        score_draws: bool,
    ) -> None:
        super().__init__(slots, steps, parameters, clamped, fixed)
        # The value each site took, by label, in the order the run
        # reached them.
        self.sites: dict[str, torch.Tensor] = {}
        # The log density of each given site's value, by label.
        self.densities: dict[str, torch.Tensor] = {}
        self.score_draws = score_draws
        # Each occurrence of a site a loop's body reaches, by label: the
        # iteration of every enclosing loop and the value taken there.
        self.occurrences: dict[str, list[tuple[tuple[int, ...], torch.Tensor]]] = {}


def _drawn(sampleable: object) -> torch.Tensor:
    """Draw from a site's sampleable as the machine's draw handler does.

    Parameters
    ----------
    sampleable : object
        The sampleable a draw step bound: a plain draw's morphism at its
        input, or the machine's `TorchSampleable`.

    Returns
    -------
    torch.Tensor
        The reparameterized draw, one per row of the sampleable's input.

    Raises
    ------
    EvaluationError
        If the sampleable offers no draw.
    """
    if isinstance(sampleable, _BoundDraw):
        given = sampleable.input
        morphism = sampleable.morphism
        if isinstance(given, torch.Tensor):
            return morphism.rsample(given)
        if isinstance(morphism, PartsScoring):
            # Equal to the draw at the packed parameters, value for value.
            return morphism.rsample_parts(given, torch.Size())
        return morphism.rsample(stack_parameters(*given))
    if isinstance(sampleable, TorchSampleable):
        return sampleable.rsample()
    raise EvaluationError(
        f"a forward run draws from a {type(sampleable).__name__}, which offers no draw"
    )


class _ForwardSample(_Instruction):
    """A site answered as a forward run answers it, and bound.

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
        """Fix, condition, or draw the site's value and bind it.

        Parameters
        ----------
        state : _Evaluation
            The forward evaluation.

        Raises
        ------
        EvaluationError
            If the site's sampleable offers no draw or no density.
        """
        assert isinstance(state, _ForwardEvaluation)
        label = self.label
        # Inside a loop the site is one stacked site, whose given value is
        # read at this iteration's entry.
        index = tuple(state.positions)
        if label in state.fixed:
            fixed = state.fixed[label]
            if index:
                fixed = occurrence_value(
                    fixed,
                    index,
                    state.slots[self.sampleable],
                    label,
                    "intervention",
                    extents=state.extents if index[-1] == 0 else None,
                )
            value = _checked(fixed, f"intervention {label!r}")
            state.steps.run.fixed.add(label)
            assert isinstance(value, torch.Tensor)
        elif label in state.steps.run.observations:
            given = state.steps.run.observations[label]
            sampleable = state.slots[self.sampleable]
            if index:
                given = occurrence_value(
                    given,
                    index,
                    sampleable,
                    label,
                    "condition",
                    extents=state.extents if index[-1] == 0 else None,
                )
            value = _checked(given, f"observation {label!r}")
            log_prob = getattr(sampleable, "log_prob", None)
            if not callable(log_prob):
                raise EvaluationError(
                    "a conditioned site needs a runtime sampleable with log_prob"
                )
            # The machine's condition handler scores the value, which
            # refuses one outside the family's support.
            density = log_prob(value)
            assert isinstance(density, torch.Tensor)
            # A stacked site's density sums its occurrences', in order.
            earlier = state.densities.get(label)
            state.densities[label] = density if earlier is None else earlier + density
            assert isinstance(value, torch.Tensor)
        else:
            sampleable = state.slots[self.sampleable]
            value = _drawn(sampleable)
            if state.score_draws:
                # The machine's draw handler scores every draw, which
                # refuses a draw its family's density does not accept.
                cast(TorchSampleable | _BoundDraw, sampleable).log_prob(value)
        state.slots[self.target] = value
        if index:
            if label not in state.occurrences:
                # The stacked site keeps the place of its first occurrence.
                state.sites[label] = value
            state.occurrences.setdefault(label, []).append((index, value))
            return
        state.sites[label] = value


class _ForwardCompiler(_Compiler):
    """Compiles a kernel's entry computation for a forward run.

    The bind chain compiles as the joint plans compile it, but each
    sample site is answered as a forward run answers it, and an
    observation whose variable the program binds itself is served by the
    machine's host function, which conditions the site on that value.
    """

    def __init__(self, kernel: ProgramKernel) -> None:
        super().__init__(kernel)
        self.result: Value | None = None

    def compile(self) -> str | None:
        """Compile the entry computation and record its return value.

        Returns
        -------
        str | None
            ``None`` when the whole computation compiled, else why not.
        """
        reason = super().compile()
        if reason is not None:
            return reason
        term: Computation = self.kernel.module.computations[0].body
        while isinstance(term, Bind):
            term = term.then
        assert isinstance(term, Return)
        self.result = term.value
        return _readable(self, term.value)

    def bind(self, binder: Local, first: Computation) -> str | None:
        """Compile one bind, answering sample sites forward.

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
        reason = super().bind(binder, first)
        if reason is not None:
            return reason
        last = self.instructions[-1]
        if isinstance(last, _Sample):
            self.instructions[-1] = _ForwardSample(
                last.target, last.label, last.sampleable
            )
        elif isinstance(last, _Draw):
            spec = last.spec
            if (
                isinstance(spec, Observe)
                and len(spec.names) == 1
                and spec.names[0] in last.step.environment
            ):
                self.instructions[-1] = _Compute(last.target, last.step, last.reads)
        return None


def _readable(compiler: _Compiler, value: Value) -> str | None:
    """Why a return value reads something outside the chain, if it does.

    Parameters
    ----------
    compiler : _Compiler
        The compiler of the chain.
    value : Value
        The return value.

    Returns
    -------
    str | None
        ``None`` when the value reads only locals the chain binds.
    """
    if isinstance(value, Var):
        return (
            None
            if compiler.read(value) is not None
            else "the return reads outside the chain"
        )
    if isinstance(value, Projection):
        return _readable(compiler, cast(Value, value.value))
    if isinstance(value, TupleValue):
        for item in value.items:
            reason = _readable(compiler, item)
            if reason is not None:
                return reason
        return None
    return f"the program returns a {type(value).__name__}"


def _read_result(compiler: _Compiler, value: Value, slots: list[object]) -> object:
    """Read a return value from the slots of a completed run.

    Parameters
    ----------
    compiler : _Compiler
        The compiler of the chain, which numbers its locals.
    value : Value
        The return value: a local, a projection of one, or a tuple.
    slots : list[object]
        The run's slots.

    Returns
    -------
    object
        The value.

    Raises
    ------
    EvaluationError
        If a projection reads a component its value does not have.
    """
    if isinstance(value, Var):
        index = compiler.read(value)
        assert index is not None
        return slots[index]
    if isinstance(value, Projection):
        source = _read_result(compiler, cast(Value, value.value), slots)
        if not isinstance(source, tuple) or value.position >= len(source):
            raise EvaluationError(
                f"projection {value.position} from a non-product runtime value"
            )
        return source[value.position]
    assert isinstance(value, TupleValue)
    return tuple(_read_result(compiler, item, slots) for item in value.items)


def _cuda_devices(x: torch.Tensor, values: Mapping[str, torch.Tensor]) -> list[int]:
    """The CUDA devices a run's tensors live on, whose generators it may draw from.

    Parameters
    ----------
    x : torch.Tensor
        The program input.
    values : Mapping[str, torch.Tensor]
        The values given.

    Returns
    -------
    list[int]
        The device indices, in order of first appearance.
    """
    devices: list[int] = []
    for tensor in (x, *values.values()):
        index = tensor.device.index
        if tensor.device.type == "cuda" and index is not None and index not in devices:
            devices.append(index)
    return devices


_GRAPHS = GraphCache()
"""The traced graphs of the forward plans, by plan and layout."""


def _fold_run_axis(fold: bool, value: torch.Tensor) -> torch.Tensor:
    """Remove the carried axis of length one from a mapped value.

    Parameters
    ----------
    fold : bool
        Whether the mapped value carries a run axis to remove.
    value : torch.Tensor
        The value of every run, with the mapped axis leading.

    Returns
    -------
    torch.Tensor
        The value at the caller's layout.
    """
    if fold and value.ndim >= 2 and value.shape[1] == 1:
        return value.reshape(value.shape[0], *value.shape[2:])
    return value


class ForwardPlan:
    """A program's forward run, compiled once for one layout of its values.

    Built by `prepare_forward`; `run` runs the program forward at values
    of the layout it was prepared for, with the operations
    `MonadicProgram.rsample` performs on the reference machine, in the
    same order.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    kernel : ProgramKernel
        Its kernel encoding at the host data given.
    compiler : _ForwardCompiler
        The compiled bind chain and its return value.
    signature : JointSignature
        The layout prepared for.
    sites : tuple[str, ...]
        The labels of the given site values.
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
        compiler: _ForwardCompiler,
        signature: JointSignature,
        sites: tuple[str, ...],
        supplied: tuple[str, ...],
        axis: _RunAxis,
        ranges: ValueRanges,
    ) -> None:
        assert compiler.result is not None
        self._program = program
        self.ranges = ranges
        self._kernel = kernel
        self._compiler = compiler
        self._instructions = tuple(compiler.instructions)
        self._slots = len(compiler.slots)
        self._result = compiler.result
        self._signature = signature
        self._sites = sites
        self._supplied = supplied
        self._axis = axis
        # The given values by name and the fixed sites by label, in the
        # order the signature lists them.
        self._names = tuple(name for name, _ in signature[1])
        self._fixed = tuple(label for label, _ in signature[2])
        self._checked = False
        self._ran_axis = axis
        # The let bindings among a run's sites, each with the program
        # that binds it.
        self._bindings: dict[str, MonadicProgram] = {}
        self._mapped_checked: set[tuple[bool, ...]] = set()

    @property
    def signature(self) -> JointSignature:
        """The layout of the input and values the plan runs at."""
        return self._signature

    def run(
        self, x: torch.Tensor, values: Mapping[str, torch.Tensor]
    ) -> tuple[ForwardOutput, dict[str, torch.Tensor]]:
        """Run the program forward once at values of the prepared layout.

        The caller has matched the layout and found no handler but those
        that fix sites on the stack, as the compiled evaluator has.

        Parameters
        ----------
        x : torch.Tensor
            The program input, one run.
        values : Mapping[str, torch.Tensor]
            The values given at sites and for let bindings, and the host
            data, by name, of the layout prepared for.

        Returns
        -------
        tuple[ForwardOutput, dict[str, torch.Tensor]]
            The program's return value, as `MonadicProgram.rsample`
            returns it; and the value of every site the run reached, by
            label, in the order reached.

        Raises
        ------
        Exception
            Any error a host step, a draw, or a given value's density
            raises.
        """
        fixed = (fixed_site_values() or {}) if self._fixed or _handler_stack() else {}
        if not self._checked:
            # The machine scores every draw, which refuses a draw whose
            # layout its family's density does not accept. The layout is
            # the plan's, so one scored run, drawing from a copy of the
            # generators' states, makes the same refusal for every run.
            with torch.random.fork_rng(devices=_cuda_devices(x, values)):
                self._evaluate(x, values, fixed, True)
            self._checked = True
        tensors = (
            x,
            *(values[name] for name in self._names),
            *(fixed[label] for label in self._fixed),
        )
        # The prepared signature fixes these tensors' shapes, dtypes
        # and devices. Their strides and gradient flags may vary.
        key = (
            torch.is_grad_enabled(),
            torch.get_default_dtype(),
            tuple(map(replay_layout, tensors)),
        )
        output, sites, _ = _GRAPHS.call_flat(self, key, self._flat, tensors)
        return output, sites

    def _mapped(
        self,
        x: torch.Tensor,
        values: Mapping[str, torch.Tensor],
        per_run: Mapping[str, bool],
        repeats: int,
        *,
        cache_shared: bool = False,
    ) -> ForwardValues:
        """Make ``repeats`` calls of ``B`` runs each, every run the plan's.

        The plan is one run's; the ``repeats * B`` runs are that run
        mapped over positions (`quivers._positions.map_runs`), each
        reading its row of the input and its entry of every value given
        one per run, and every draw independent across the runs. The
        mapped run is recorded once per layout as the operations beneath
        the mapping (`quivers._traced`), which later calls replay; a run
        whose operations carry gradients is mapped on every call.

        Parameters
        ----------
        x : torch.Tensor
            The input of one call, ``B`` rows.
        values : Mapping[str, torch.Tensor]
            The values given at sites and for let bindings, and the host
            data, by name: each one per run along a leading axis of
            length ``B``, or one value every run shares, at the layout
            the plan was prepared for.
        per_run : Mapping[str, bool]
            Whether each value, and each fixed site's value, is given one
            per run.
        repeats : int
            The number of calls.
        cache_shared : bool
            Whether the caller classified the values through the program's
            own input contract and may cache the shared layout.

        Returns
        -------
        ForwardValues
            The calls' return values, and every site's and let binding's
            values, each with a leading axis of length ``repeats * B``,
            the runs of a call consecutive along it, ahead of one run's
            value, and each given site's log densities in every run.

        Raises
        ------
        RefusedRunError
            If a check of its values refuses a run.
        Exception
            Any other error a host step, a draw, or a given value's
            density raises.
        """
        fixed = (fixed_site_values() or {}) if self._fixed else {}
        runs = int(x.shape[0])
        tensors = (
            x,
            *(values[name] for name in self._names),
            *(fixed[label] for label in self._fixed),
        )
        layout = tuple(
            per_run.get(name, False) for name in (*self._names, *self._fixed)
        )

        def mapped(
            *arguments: torch.Tensor, score_draws: bool = False
        ) -> ForwardValues:
            """Make every run at once.

            Parameters
            ----------
            *arguments : torch.Tensor
                The input, each given value in the plan's order, and each
                fixed site's value.
            score_draws : bool
                Whether each drawn value is scored.

            Returns
            -------
            ForwardValues
                The output, sites, and given densities, one entry per position.
            """
            given = len(self._names) + 1
            rows = arguments[0]
            indices = torch.arange(runs, device=rows.device).repeat(repeats)
            named = dict(zip(self._names, arguments[1:given], strict=True))
            pinned = dict(zip(self._fixed, arguments[given:], strict=True))

            def entry(
                name: str, value: torch.Tensor, index: torch.Tensor
            ) -> torch.Tensor:
                """One run's entry of a value.

                Parameters
                ----------
                name : str
                    The value's name or site label.
                value : torch.Tensor
                    The value.
                index : torch.Tensor
                    The run's row.

                Returns
                -------
                torch.Tensor
                    The run's entry at a call of one run's layout.
                """
                if not per_run.get(name, False):
                    return value
                if name not in self._kernel.scanned and (
                    name in self._sites or name in pinned
                ):
                    return value[index]
                return value[index].unsqueeze(0)

            def one(
                index: torch.Tensor,
            ) -> ForwardValues:
                """The run at one position.

                Parameters
                ----------
                index : torch.Tensor
                    The run's row.

                Returns
                -------
                ForwardValues
                    Its output, sites, and given densities.
                """
                return self._evaluate(
                    rows[index].unsqueeze(0),
                    {name: entry(name, value, index) for name, value in named.items()},
                    {
                        label: entry(label, value, index)
                        for label, value in pinned.items()
                    },
                    score_draws,
                )

            return map_runs(one, indices)

        if layout not in self._mapped_checked:
            with torch.random.fork_rng(devices=_cuda_devices(x, values)):
                mapped(*tensors, score_draws=True)
            self._mapped_checked.add(layout)
        key = (
            "mapped",
            repeats,
            layout,
            torch.is_grad_enabled(),
            torch.get_default_dtype(),
            tuple(map(tensor_layout, tensors)),
        )
        result = _GRAPHS.call_flat(self, key, mapped, tensors, physical=True)
        if (
            cache_shared
            and runs == 1
            and not self._fixed
            and not any(layout)
            and _shared_sample_layout(self._program)
            and all(
                type(tensor) is torch.Tensor and tensor.layout == torch.strided
                for tensor in tensors
            )
        ):
            prepared = _PREPARED.get(self._program)
            if prepared is not None and prepared.get(self.signature) is self:
                # The mapped callable closes over the flags, never the values.
                per_run = dict(per_run)
                prepared.mapped = _SharedRunReplay(self, tensors, repeats, key, mapped)
        return result

    def run_mapped(
        self,
        x: torch.Tensor,
        values: Mapping[str, torch.Tensor],
        per_run: Mapping[str, bool],
        repeats: int,
        fold: bool = True,
    ) -> MappedValues:
        """Run the mapped plan and assemble the returns and its site values.

        Parameters
        ----------
        x : torch.Tensor
            The input of one call, one row per run.
        values : Mapping[str, torch.Tensor]
            The values given at sites and for let bindings, and the host data.
        per_run : Mapping[str, bool]
            Whether each value, and each fixed site's value, is given per run.
        repeats : int
            The number of calls.
        fold : bool
            Whether to remove the carried run axis of length one.

        Returns
        -------
        MappedValues
            The return value, sites, let bindings, their given densities,
            and the flags for their carried run axes.
        """
        return self._assemble_mapped(self._mapped(x, values, per_run, repeats), fold)

    def _assemble_mapped(self, result: ForwardValues, fold: bool) -> MappedValues:
        """Separate sites and bindings and apply the caller's run-axis policy.

        Parameters
        ----------
        result : ForwardValues
            The return value, named values and densities from one mapped call.
        fold : bool
            Whether to fold a singleton run axis into the leading dimension.

        Returns
        -------
        MappedValues
            The output, sites, bindings, densities and run-axis flags.
        """
        output, sites, densities = result
        axis = self._ran_axis

        carried = {
            label: axis.carries(self._bindings[label], label)
            if label in self._bindings
            else axis.site(label)
            for label in sites
        }
        bindings = {
            label: _fold_run_axis(fold and carried[label], value)
            for label, value in sites.items()
            if label in self._bindings
        }
        sites = {
            label: _fold_run_axis(fold and carried[label], value)
            for label, value in sites.items()
            if label not in self._bindings
        }
        densities = {
            label: value.reshape(value.shape[0], -1).sum(-1)
            for label, value in densities.items()
        }
        return self._fold_output(output, fold), sites, bindings, densities, carried

    def _fold_output(self, output: ForwardOutput, fold: bool) -> ForwardOutput:
        """Return the draws, removing a carried run axis when requested.

        Parameters
        ----------
        output : ForwardOutput
            The return values from the mapped run.
        fold : bool
            Whether to remove a carried run axis of length one.

        Returns
        -------
        ForwardOutput
            The return values at the caller's layout.
        """
        if not fold:
            return output
        axis = self._ran_axis
        program = self._program
        if isinstance(output, torch.Tensor):
            return _fold_run_axis(
                axis.carries(program, program._return_vars[0]), output
            )
        keys = (
            program._return_labels if program._return_labels else program._return_vars
        )
        names = dict(zip(keys, program._return_vars, strict=True))
        return {
            key: _fold_run_axis(axis.carries(program, names[key]), value)
            for key, value in output.items()
        }

    def _flat(self, *tensors: torch.Tensor) -> ForwardValues:
        """Run the plan at its tensors in the order `run` lays them out.

        Parameters
        ----------
        *tensors : torch.Tensor
            The input, each given value in the plan's order, and each
            fixed site's value in label order.

        Returns
        -------
        ForwardValues
            The output, the sites and let bindings, and the given sites'
            log densities of the run.
        """
        names = self._names
        given = len(names) + 1
        values = dict(zip(names, tensors[1:given], strict=True))
        fixed = dict(zip(self._fixed, tensors[given:], strict=True))
        return self._evaluate(tensors[0], values, fixed, False)

    def _evaluate(
        self,
        x: torch.Tensor,
        values: Mapping[str, torch.Tensor],
        fixed: Mapping[str, torch.Tensor],
        score_draws: bool,
    ) -> ForwardValues:
        """Run the plan's instructions once, as `run` describes.

        Parameters
        ----------
        x : torch.Tensor
            The program input, one run.
        values : Mapping[str, torch.Tensor]
            The values given and the host data, by name.
        fixed : Mapping[str, torch.Tensor]
            The value of each site an intervention fixes, by label.
        score_draws : bool
            Whether each drawn value is scored, as the machine scores it.

        Returns
        -------
        ForwardValues
            The output, the sites and let bindings, and the given sites'
            log densities of the run.

        Raises
        ------
        Exception
            Any error a host step, a draw, or a given value's density
            raises.
        """
        kernel = self._kernel
        program = self._program
        run_sites = _observations_in_visit_order(
            kernel,
            {
                label: _run_slice(kernel, label, values[label], 1, 0)
                for label in self._sites
            },
        )
        axis = self._axis.copy()
        # The classification of the bindings a run computes, which the
        # layout fixes: a mapped run reads its output's layout from it.
        self._ran_axis = axis
        run = RunContext(
            kernel=kernel,
            validator=host_value,
            observations={
                label: _canonical(_site_morphism(kernel, label), value)
                for label, value in run_sites.items()
            },
            supplied={name: values[name] for name in self._supplied},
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
        state = _ForwardEvaluation(
            slots,
            _HostSteps(run, x, axis),
            parameters,
            {},
            {
                label: _run_slice(kernel, label, value, 1, 0)
                for label, value in fixed.items()
            },
            score_draws,
        )
        for instruction in self._instructions:
            instruction.execute(state)
        # The let bindings a trace records as deterministic sites; one a
        # loop's body binds is stacked over its occurrences, as a site is.
        lets: dict[str, list[tuple[tuple[int, ...], torch.Tensor]]] = {}
        for kind, step, result, index in state.events:
            if (
                kind == "step"
                and step is not None
                and step.kind == "let"
                and step.spec is not None
                and isinstance(result, torch.Tensor)
            ):
                name = step.spec.name
                self._bindings[name] = step.program
                if not index:
                    state.sites[name] = result
                    continue
                if name not in lets:
                    state.sites[name] = result
                lets.setdefault(name, []).append((index, result))
        for name, group in lets.items():
            state.sites[name] = cast(
                torch.Tensor,
                stacked_occurrences(
                    name,
                    [index for index, _ in group],
                    [value for _, value in group],
                    axis.carries(self._bindings[name], name),
                ),
            )
        for label, group in state.occurrences.items():
            # A draw leads with its rows, which the stacked value keeps
            # first.
            state.sites[label] = cast(
                torch.Tensor,
                stacked_occurrences(
                    label,
                    [index for index, _ in group],
                    [value for _, value in group],
                    True,
                ),
            )
        output = _read_result(self._compiler, self._result, slots)
        if program._return_is_single:
            assert isinstance(output, torch.Tensor)
            return output, state.sites, state.densities
        assert isinstance(output, tuple)
        keys = (
            program._return_labels if program._return_labels else program._return_vars
        )
        returned: dict[str, torch.Tensor] = {}
        for key, item in zip(keys, output, strict=True):
            assert isinstance(item, torch.Tensor)
            returned[key] = item
        return returned, state.sites, state.densities


def prepare_forward(
    program: MonadicProgram,
    x: torch.Tensor,
    values: Mapping[str, torch.Tensor],
) -> ForwardPlan | str:
    """Compile a program's forward run for the layout of given values.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        The program input.
    values : Mapping[str, torch.Tensor]
        The values given at sites and for let bindings, and the host
        data, by name.

    Returns
    -------
    ForwardPlan | str
        The plan, or why the program at these values runs on the
        reference machine instead: an input of more than one run, a
        value that is not a tensor, a handler on the stack that does more
        than fix sites, or an entry computation that is not a bind chain
        of host steps, requests, and loops of such chains.

    Raises
    ------
    ValueError
        If the values are refused as `MonadicProgram.rsample` refuses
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
    compiler = _ForwardCompiler(kernel)
    reason = compiler.compile()
    if reason is not None:
        return reason
    axis = _RunAxis(program, {name: per_run_data.get(name, False) for name in data})
    for label, value in sites.items():
        axis.given(
            program,
            label,
            _site_carries(kernel, label, _run_slice(kernel, label, value, 1, 0)),
        )
    return ForwardPlan(
        program,
        kernel,
        compiler,
        joint_signature(x, values),
        tuple(sites),
        tuple(supplied),
        axis,
        ranges,
    )


#: The most layouts of one program kept prepared for forward runs; past
#: it the least recently run layout is dropped.
LAYOUTS_PER_PROGRAM = 16


class _SingleRunReplay:
    """The latest prepared graph layout, with no values held across calls."""

    def __init__(self, plan: ForwardPlan, tensors: tuple[torch.Tensor, ...]) -> None:
        self.plan = plan
        layouts = (plan.signature[0], *(layout for _, layout in plan.signature[1]))
        replay = tuple(map(replay_layout, tensors))
        self.layouts = tuple(zip(layouts, replay, strict=True))
        self.key = (torch.is_grad_enabled(), torch.get_default_dtype(), replay)

    def arguments(
        self, x: torch.Tensor, values: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, ...] | None:
        """Return the live tensors when each still matches the graph layout."""
        if (
            tuple(values) != self.plan._names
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
        return tensors


def _shared_sample_layout(program: MonadicProgram) -> bool:
    """Whether the compiled evaluator alone runs the program, unobserved."""
    return (
        not _handler_stack() and not evaluating() and _program_obstacle(program) is None
    )


class _SharedRunReplay(_SingleRunReplay):
    """A mapped draw over one input row with wholly shared arguments."""

    def __init__(
        self,
        plan: ForwardPlan,
        tensors: tuple[torch.Tensor, ...],
        repeats: int,
        graph_key: tuple[object, ...],
        mapped: Callable[..., ForwardValues],
    ) -> None:
        super().__init__(plan, tensors)
        self.repeats = repeats
        self.graph_key = graph_key
        self.mapped = mapped
        program = plan._program
        self.shared = program.host_data_shared
        self.types = tuple(program.host_data_types.get(name) for name in plan._names)

    def draw(
        self,
        x: torch.Tensor,
        values: dict[str, torch.Tensor],
        repeats: int,
    ) -> ForwardValues | None:
        """Replay the mapped graph if its layout and host declarations still match."""
        program = self.plan._program
        if (
            self.repeats != repeats
            or self.shared != program.host_data_shared
            or self.types != tuple(program.host_data_types.get(name) for name in values)
            or not _shared_sample_layout(program)
        ):
            return None
        tensors = self.arguments(x, values)
        if tensors is None or not self.plan.ranges.hold(values):
            return None
        return _GRAPHS.call_flat(
            self.plan, self.graph_key, self.mapped, tensors, physical=True
        )


class _PreparedForwardPlans(dict[JointSignature, ForwardPlan | str]):
    """A program's prepared layouts and the most recent single-run replay."""

    replay: _SingleRunReplay | None = None
    mapped: _SharedRunReplay | None = None


_PREPARED: weakref.WeakKeyDictionary[MonadicProgram, _PreparedForwardPlans] = (
    weakref.WeakKeyDictionary()
)
"""The forward plans prepared, by program and layout, with the reason a
layout runs on the reference machine in place of a plan."""

type _MappedSignature = tuple[
    JointSignature, tuple[TypeExpr | None, ...], frozenset[str]
]
"""The supplied layout and the checked host data types it was validated against."""

_MAPPED_LAYOUTS: weakref.WeakKeyDictionary[
    MonadicProgram,
    dict[_MappedSignature, tuple[weakref.ReferenceType[ForwardPlan], dict[str, bool]]],
] = weakref.WeakKeyDictionary()
"""Mapped layouts and their one-run plans, without extending plan lifetimes."""


def compiled_forward(
    program: MonadicProgram, x: torch.Tensor, values: Mapping[str, torch.Tensor]
) -> ForwardPlan | str:
    """The forward plan of a call's layout, prepared on first use and kept.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        The program input.
    values : Mapping[str, torch.Tensor]
        The values given and the host data, by name.

    Returns
    -------
    ForwardPlan | str
        The plan, or why the call runs on the reference machine.

    Raises
    ------
    ValueError
        If the values are refused as `prepare_forward` refuses them.
    TypeError
        If host data has the wrong element type.
    """
    handlers = _handler_stack()
    reason = _machine_obstacle(program) if handlers else _program_obstacle(program)
    if reason is not None:
        return reason
    reason = untensored_value(program, values)
    if reason is not None:
        return reason
    signature = (
        joint_signature(x, values) if handlers else _joint_signature(x, values, {})
    )
    prepared = _PREPARED.get(program)
    if prepared is None:
        prepared = _PreparedForwardPlans()
        _PREPARED[program] = prepared
    plan = prepared.pop(signature, None)
    if prepared.replay is not None and prepared.replay.plan is not plan:
        prepared.replay = None
    if prepared.mapped is not None and prepared.mapped.plan is not plan:
        prepared.mapped = None
    if plan is None:
        plan = prepare_forward(program, x, values)
        if len(prepared) >= LAYOUTS_PER_PROGRAM:
            del prepared[next(iter(prepared))]
    elif isinstance(plan, ForwardPlan):
        recheck_host_data(program, x, values, plan.ranges)
    prepared[signature] = plan
    return plan


def sample_program(
    program: MonadicProgram,
    x: torch.Tensor,
    sample_shape: torch.Size,
    observations: Mapping[str, GivenValue] | None,
) -> ForwardOutput:
    """Run a program forward by its layout's plan, or on the machine.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        Program input.
    sample_shape : torch.Size
        Leading sample dimensions, each element one independent run.
    observations : Mapping[str, GivenValue] or None
        Values to clamp sites and let bindings to, and host data. A call
        given a structured datum, which has no tensor layout, runs on the
        reference machine.

    Returns
    -------
    ForwardOutput
        The program's return value, with ``sample_shape`` in front.
    """
    given = host_observations(observations)
    values = {
        name: value for name, value in given.items() if isinstance(value, torch.Tensor)
    }
    if untensored_value(program, given) is not None:
        # A plan lays every value out as a tensor; a structured datum is
        # read by the machine.
        return REFERENCE_EVALUATOR.sample_program(
            program, x, sample_shape, observations
        )
    runs = int(x.shape[0]) if x.dim() else 1
    if not sample_shape and runs == 1:
        prepared = _PREPARED.get(program)
        replay = prepared.replay if prepared is not None else None
        if (
            replay is not None
            and not _handler_stack()
            and not evaluating()
            and _program_obstacle(program) is None
        ):
            tensors = replay.arguments(x, values)
            if tensors is not None and replay.plan.ranges.hold(values):
                return _GRAPHS.call_flat(
                    replay.plan, replay.key, replay.plan._flat, tensors
                )[0]
        plan = compiled_forward(program, x, values)
        if isinstance(plan, ForwardPlan):
            output = plan.run(x, values)[0]
            if not plan._fixed and not _handler_stack() and not evaluating():
                tensors = (x, *values.values())
                if all(
                    type(value) is torch.Tensor and value.layout == torch.strided
                    for value in tensors
                ):
                    recent = _SingleRunReplay(plan, tensors)
                    prepared = _PREPARED.get(program)
                    if (
                        prepared is not None
                        and next(reversed(prepared.values()), None) is plan
                    ):
                        prepared.replay = recent
            return output
    elif x.dim():
        count = math.prod(int(extent) for extent in sample_shape)
        result = _mapped_call(program, x, values, count)
        if not isinstance(result, str):
            plan, drawn = result
            output = plan._fold_output(drawn[0], runs > 1)
            lead = (*sample_shape, runs) if runs > 1 else tuple(sample_shape)
            if isinstance(output, torch.Tensor):
                return output.reshape(*lead, *output.shape[1:])
            return {
                key: value.reshape(*lead, *value.shape[1:])
                for key, value in output.items()
            }
    return REFERENCE_EVALUATOR.sample_program(program, x, sample_shape, observations)


def forward_runs(
    program: MonadicProgram,
    x: torch.Tensor,
    values: Mapping[str, torch.Tensor],
    repeats: int = 1,
    *,
    fold: bool = True,
) -> MappedValues | str:
    """Make ``repeats`` calls of a program's runs by one run's plan, mapped.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        The input of one call, ``B`` rows.
    values : Mapping[str, torch.Tensor]
        The values given at sites and for let bindings, and the host
        data: each one per run along a leading axis of length ``B``, or
        one value every run shares.
    repeats : int
        The number of calls.
    fold : bool
        Whether a value whose one run leads with the run axis of length
        one is read without it (`ForwardPlan.run_mapped`).

    Returns
    -------
    MappedValues | str
        The output, the sites, the given sites' log densities, and the
        sites' run-axis flags, as `ForwardPlan.run_mapped` returns them; or why one run of the call has no plan, which the
        reference machine then makes.

    Raises
    ------
    ValueError
        If a value is laid out neither one per run nor shared, or is
        refused as `MonadicProgram.rsample` refuses it.
    RefusedRunError
        If a check of its values refuses a run.
    """
    result = _mapped_call(program, x, values, repeats)
    if isinstance(result, str):
        return result
    plan, drawn = result
    return plan._assemble_mapped(drawn, fold)


def _mapped_call(
    program: MonadicProgram,
    x: torch.Tensor,
    values: Mapping[str, torch.Tensor],
    repeats: int,
) -> tuple[ForwardPlan, ForwardValues] | str:
    """Reuse the same guarded draw for sampling and full forward traces.

    Only the contract-checked path may remember a classification. Callers
    passing explicit flags to run_mapped still control each invocation.

    Parameters
    ----------
    program : MonadicProgram
        The program whose layout determines the replay.
    x : torch.Tensor
        Input rows for one call.
    values : Mapping[str, torch.Tensor]
        The current observations and host data.
    repeats : int
        Number of independent calls.

    Returns
    -------
    tuple[ForwardPlan, ForwardValues] or str
        The plan and its unassembled output, or the reason for falling back.
    """
    prepared = _PREPARED.get(program)
    if prepared is not None and prepared.mapped is not None and type(values) is dict:
        replay = prepared.mapped
        result = replay.draw(x, values, repeats)
        if result is not None:
            return replay.plan, result
    layout = _mapped_layout(program, x, values)
    if isinstance(layout, str):
        return layout
    plan, per_run = layout
    return plan, plan._mapped(
        x, values, per_run, repeats, cache_shared=type(values) is dict
    )


def _mapped_layout(
    program: MonadicProgram, x: torch.Tensor, values: Mapping[str, torch.Tensor]
) -> tuple[ForwardPlan, dict[str, bool]] | str:
    """Find the plan and the per-run flags for a mapped call's layout.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        The input, with one row for each run of a call.
    values : Mapping[str, torch.Tensor]
        The host data and values of the given sites and bindings.

    Returns
    -------
    tuple[ForwardPlan, dict[str, bool]] or str
        The one-run plan and the names given per run, or a refusal.
    """
    reason = untensored_value(program, values)
    if reason is not None:
        return reason
    plain = all(type(value) is torch.Tensor for value in (x, *values.values()))
    handlers = _handler_stack()
    reason = _machine_obstacle(program) if handlers else _program_obstacle(program)
    if reason is not None:
        return reason
    if evaluating() or handlers or not plain:
        # Tensor subclasses can customize the host checks.
        return _prepare_mapped_layout(program, x, values)
    signature = (
        _joint_signature(x, values, {}),
        tuple(program.host_data_types.get(name) for name in values),
        program.host_data_shared,
    )
    cached = _MAPPED_LAYOUTS.get(program)
    if cached is None:
        cached = {}
        _MAPPED_LAYOUTS[program] = cached
    entry = cached.pop(signature, None)
    if entry is not None:
        plan = entry[0]()
        if plan is not None and plan.ranges.hold(values):
            cached[signature] = entry
            return plan, entry[1]
    resolved = _prepare_mapped_layout(program, x, values)
    if not isinstance(resolved, str):
        if len(cached) >= LAYOUTS_PER_PROGRAM:
            del cached[next(iter(cached))]
        plan, per_run = resolved
        cached[signature] = weakref.ref(plan), per_run
    return resolved


def _prepare_mapped_layout(
    program: MonadicProgram, x: torch.Tensor, values: Mapping[str, torch.Tensor]
) -> tuple[ForwardPlan, dict[str, bool]] | str:
    """Validate a mapped call's values and prepare its one-run layout.

    Parameters
    ----------
    program : MonadicProgram
        The program whose layout is prepared.
    x : torch.Tensor
        The input, one row per run of the call.
    values : Mapping[str, torch.Tensor]
        Every value given to the call, either shared or with a leading run axis.

    Returns
    -------
    tuple[ForwardPlan, dict[str, bool]] or str
        The plan for an example row and the per-run classification of the
        values, or a reason a plan does not support the layout.
    """
    runs = int(x.shape[0])
    sites, _, data = _split_observations(program, values)
    kernel = _cached_kernel(program, tuple(sorted(data)))
    _check_sequence_layouts(kernel, values)
    per_run = values_per_run(program, values, runs)
    per_run |= {
        label: _given_per_run(kernel, label, value, runs)
        for label, value in (fixed_site_values() or {}).items()
        if _site_morphism(kernel, label) is not None
    }
    example = {
        name: (value[0] if name in sites and name not in kernel.scanned else value[:1])
        if per_run[name]
        else value
        for name, value in values.items()
    }
    plan = compiled_forward(program, x[:1], example)
    if isinstance(plan, str):
        return plan
    return plan, per_run


__all__: list[str] = []
