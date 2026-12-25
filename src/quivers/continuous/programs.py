"""Monadic programs: sequenced probabilistic programs as ContinuousMorphisms.

A MonadicProgram defines a ContinuousMorphism via monadic sequencing
of draw steps. Each step samples from a named morphism, optionally
conditioned on previously drawn variables, and binds the result.
The program returns one or more of the bound variables as its output.
Sequencing is Kleisli composition for the probability monad, as in
the ``let x ~ D in ...`` bindings of probabilistic programming
languages.

Features
--------
- Single and tuple returns: ``return x`` or ``return (x, y, z)``
- Named input parameters for product-domain sub-programs
- Multi-argument draw steps: ``let z <- sample f(x, y)``
- Destructuring draws from tuple-returning sub-programs:
  ``let (a, b) <- sample sub``

Example
-------
Given morphisms f : A -> B and g : B -> C, the monadic program::

    program p : A -> C
        let x <- sample f
        let y <- sample g(x)
        return y

is equivalent to the composition f >> g, but the program form
allows fan-out (using the input in multiple draws) and
non-linear variable dependency graphs.

A program can draw a tuple from another program and destructure it::

    program pair : X -> R * R
        let a <- sample Normal(loc=0.0, scale=1.0)
        let b <- sample Normal(loc=a, scale=1.0)
        return (a, b)

    program main : X -> R
        let (u, v) <- program pair
        let s = u + v
        let w <- sample Normal(loc=s, scale=1.0)
        return w
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import nn
from torch.distributions import constraints as _constraints

from quivers._lazy import lazy_module
from quivers._positions import demand, largest
from quivers.continuous._closed_probability import _check_trial_count_source
from quivers.continuous.morphisms import (
    AnySpace,
    ContinuousMorphism,
    SampledComposition,
    _event_dim,
)
from quivers.continuous.spaces import ContinuousSpace, ProductSpace
from quivers.continuous.program_steps import (
    Call,
    Draw,
    Indexed,
    Let,
    Observe,
    Scan,
    Score,
    Step,
    StepArgument,
)
from quivers.continuous.parameter_parts import (
    ParameterParts,
    parameter_dtype as _parameter_dtype,
    stack_parameters,
)
from quivers.continuous.plate import PlateDraw, VectorisedObserve
from quivers.continuous.deterministic import SequenceFunction
from quivers.continuous.scan import ScanMorphism
from quivers.core.morphisms import Morphism, as_torch_module
from quivers.core.objects import FinSet, ProductSet
from quivers.qiec.types import IndexTerm, TypeExpr
from quivers.qiec.programs import ProgramEntry


type HostDatum = (
    torch.Tensor
    | int
    | float
    | bool
    | str
    | None
    | tuple[HostDatum, ...]
    | list[HostDatum]
    | Mapping[str, HostDatum]
)
"""A host datum as a run is given it: a tensor, or parsed JSON."""

type GivenValue = (
    HostDatum
    | evaluator.RuntimeConstructor
    | evaluator.RuntimeRecord
    | evaluator.RuntimeVariant
    | evaluator.RuntimeInjection
    | structured_sampleables.FiniteSampleable
)
"""A value a run is given by name: a host datum; a value of the core as the
machine holds it, such as a typed point at a finite structured site; or a
finite structured law, as an argument of a checked program."""


def _first_run(value: torch.Tensor) -> torch.Tensor:
    """Read a run's first row, using a view to remove a singleton axis."""
    if type(value) is torch.Tensor and value.ndim and value.shape[0] == 1:
        return value.squeeze(0)
    return value[0]


def _lookup_arg(
    env: Mapping[str, torch.Tensor],
    arg: StepArgument,
    carries: Callable[[str], bool] | None = None,
) -> torch.Tensor:
    """Resolve a draw or observe argument against the environment.

    Parameters
    ----------
    env : Mapping[str, torch.Tensor]
        The bindings so far.
    arg : StepArgument
        A binding's name, or an
        [`Indexed`][quivers.continuous.program_steps.Indexed] gather,
        which indexes the binding at each index binding in turn.
    carries : Callable[[str], bool] | None
        Whether a binding leads with the run axis of one run of the
        program. A gather is taken within the run: the run axis is
        dropped from the table and the indices before indexing and
        restored on the result, so an index never reads the run axis.
        ``None`` treats no binding as carrying it.

    Returns
    -------
    torch.Tensor
        The argument's value.

    Raises
    ------
    KeyError
        If a name the argument reads is unbound.
    """
    if isinstance(arg, Indexed):
        if arg.name not in env:
            raise KeyError(arg.name)
        tensor = env[arg.name]
        carried = carries is not None and carries(arg.name)
        if carried:
            tensor = _first_run(tensor)
        for ix in arg.indices:
            if ix not in env:
                raise KeyError(ix)
            index = env[ix]
            if carries is not None and carries(ix):
                index = _first_run(index)
                carried = True
            tensor = tensor[index]
        return tensor.unsqueeze(0) if carried else tensor
    if arg in env:
        return env[arg]
    raise KeyError(arg)


def _arg_carries(arg: StepArgument, carries: Callable[[str], bool]) -> bool:
    """Whether an argument's value leads with the run axis of one run.

    Parameters
    ----------
    arg : StepArgument
        A binding's name, or a gather of one.
    carries : Callable[[str], bool]
        Whether a binding leads with the run axis.

    Returns
    -------
    bool
        For a name, its flag; for a gather, whether the table or any
        index carries the run axis, which the gathered value then keeps.
    """
    if isinstance(arg, Indexed):
        return carries(arg.name) or any(carries(ix) for ix in arg.indices)
    return carries(arg)


def _argument_widths(domain: AnySpace, count: int) -> tuple[int | None, ...]:
    """The event width of each argument a morphism's domain reads.

    Parameters
    ----------
    domain : AnySpace
        The morphism's domain.
    count : int
        How many arguments the step passes.

    Returns
    -------
    tuple[int | None, ...]
        One width per argument: the whole domain's for a single
        argument, a product factor's for each of as many arguments as
        the product has factors, and ``None`` where the domain does not
        split that way.
    """
    if count == 1:
        return (_event_dim(domain),)
    if isinstance(domain, ProductSpace) and len(domain.components) == count:
        return tuple(_event_dim(component) for component in domain.components)
    return (None,) * count


def _bound_names(step: Step) -> tuple[str, ...]:
    """The names a step binds.

    Parameters
    ----------
    step : Step
        A program step.

    Returns
    -------
    tuple[str, ...]
        A draw's or observe's names, or a let's or score's one name.
    """
    if isinstance(step, Draw | Observe):
        return step.names
    if isinstance(step, Let | Score | Call | Scan):
        return (step.name,)
    raise TypeError(f"{type(step).__name__} is not a program step")


def _runs_a_scan(morphism: ContinuousMorphism | Morphism) -> bool:
    """Whether a morphism runs a scan.

    Parameters
    ----------
    morphism : ContinuousMorphism | Morphism
        A draw's morphism.

    Returns
    -------
    bool
        ``True`` for a [`ScanMorphism`][quivers.continuous.ScanMorphism],
        or a composition with one among its factors.
    """
    if isinstance(morphism, ScanMorphism):
        return True
    if isinstance(morphism, SampledComposition):
        return any(_runs_a_scan(factor) for factor in morphism.factors)
    return False


def _is_deterministic(morphism: ContinuousMorphism | Morphism) -> bool:
    """Whether a morphism's law is a point mass at every input.

    Parameters
    ----------
    morphism : ContinuousMorphism | Morphism
        A draw's morphism.

    Returns
    -------
    bool
        ``True`` for a deterministic map, and for a composition of such maps
        alone.
    """
    if isinstance(morphism, SampledComposition):
        return all(_is_deterministic(factor) for factor in morphism.factors)
    return isinstance(morphism, ContinuousMorphism) and morphism.is_point_mass


def _check_call(step: Call) -> MonadicProgram:
    """Check a call step's callee against its arguments.

    Parameters
    ----------
    step : Call
        The step.

    Returns
    -------
    MonadicProgram
        The callee.

    Raises
    ------
    ValueError
        If the callee is not a program returning one value, or the
        arguments do not match its parameters.
    """
    callee = step.program
    if not isinstance(callee, MonadicProgram) or not callee._return_is_single:
        raise ValueError(
            f"call {step.name!r}: the callee must be a MonadicProgram returning "
            f"one value"
        )
    arity = len(callee._params) if callee._params is not None else 1
    if len(step.args) != arity:
        raise ValueError(
            f"call {step.name!r}: the callee takes {arity} argument(s), "
            f"got {len(step.args)}"
        )
    return callee


def _check_scan(step: Scan) -> MonadicProgram:
    """Check a scan step's step program and initial state.

    Parameters
    ----------
    step : Scan
        The step.

    Returns
    -------
    MonadicProgram
        The step program.

    Raises
    ------
    ValueError
        If the step program is not a program of an entry and a state
        returning one value, or the initial state is not a vector of
        the state's width.
    """
    body = step.step
    if (
        not isinstance(body, MonadicProgram)
        or body._params is None
        or len(body._params) != 2
        or not body._return_is_single
    ):
        raise ValueError(
            f"scan {step.name!r}: the step must be a MonadicProgram of two "
            f"parameters, the entry and the previous state, returning the "
            f"next state"
        )
    if step.initial is not None and step.initial_from is not None:
        raise ValueError(
            f"scan {step.name!r}: the initial state is both a tensor and the "
            f"binding {step.initial_from!r}; give one"
        )
    if step.initial is not None:
        width = getattr(body.codomain, "dim", None)
        if step.initial.dim() != 1 or (
            width is not None and int(step.initial.shape[0]) != int(width)
        ):
            raise ValueError(
                f"scan {step.name!r}: the initial state has shape "
                f"{tuple(step.initial.shape)}, not the ({width},) of the state"
            )
    return body


def step_key(step: Draw | Observe) -> str:
    """The submodule name a program registers a draw's morphism under.

    Parameters
    ----------
    step : Draw | Observe
        A draw or observe step.

    Returns
    -------
    str
        ``_step_`` followed by the step's first bound name.
    """
    return f"_step_{step.names[0]}"


def _argument_text(arg: StepArgument) -> str:
    """Render a step argument as the source form it stands for.

    Parameters
    ----------
    arg : StepArgument
        A binding's name, or an indexed gather of one.

    Returns
    -------
    str
        ``name`` or ``name[index, ...]``.
    """
    if isinstance(arg, Indexed):
        return f"{arg.name}[{', '.join(arg.indices)}]"
    return arg


class ProgramEvaluator(Protocol):
    """What runs a program: plans compiled once per program and layout of
    its values, which agree with the reference machine, and the machine
    itself under the handler stack where a run needs it.

    The evaluator lives in `quivers.effects`, which builds on programs;
    it installs itself here when imported, so a program's own methods
    reach it without the program package depending on the effects
    package at import.
    """

    def sample_program(
        self,
        program: MonadicProgram,
        x: torch.Tensor,
        sample_shape: torch.Size,
        observations: Mapping[str, GivenValue] | None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Run the program forward.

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
        ...

    def log_joint(
        self,
        program: MonadicProgram,
        x: torch.Tensor,
        intermediates: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Score the program at values for all of its draws.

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
            The joint log density of each run of the input, shape
            ``(B,)``.
        """
        ...


_EVALUATOR: ProgramEvaluator | None = None

if TYPE_CHECKING:
    from quivers.effects import joint_plan
    from quivers.qiec import evaluator, structured_sampleables
    from quivers.qiec.checking import KernelRegistry
    from quivers.qiec.module import NamedComputation
else:
    joint_plan = lazy_module("quivers.effects.joint_plan")
    evaluator = lazy_module("quivers.qiec.evaluator")
    structured_sampleables = lazy_module("quivers.qiec.structured_sampleables")


def install_evaluator(evaluator: ProgramEvaluator) -> None:
    """Install the evaluator every program's methods run through.

    Parameters
    ----------
    evaluator : ProgramEvaluator
        The evaluator.
    """
    global _EVALUATOR
    _EVALUATOR = evaluator


def _evaluator() -> ProgramEvaluator:
    """The installed evaluator.

    Returns
    -------
    ProgramEvaluator
        The installed evaluator, or, when none is installed yet, the
        compiled evaluator, which importing `quivers.effects.joint_plan`
        installs.

    Raises
    ------
    RuntimeError
        If importing that module installs no evaluator.
    """
    if _EVALUATOR is None:
        # The compiled evaluator registers itself while the module loads.
        getattr(joint_plan, "COMPILED_EVALUATOR", None)
    installed = _EVALUATOR
    if installed is None:
        raise RuntimeError("quivers.effects.joint_plan installed no program evaluator")
    return installed


class MonadicProgram(ContinuousMorphism):
    """A probabilistic program defined by monadic sequencing of draw steps.

    Each draw step samples from a ContinuousMorphism and binds the
    result to one or more named variables. Later steps can reference
    earlier bindings as their input. The program's output is the
    value(s) of the designated return variable(s).

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        The program's input space.
    codomain : SetObject or ContinuousSpace
        The program's output space.
    steps : Sequence[Step]
        The program body, in order: [`Draw`][quivers.continuous.Draw],
        [`Observe`][quivers.continuous.Observe],
        [`Let`][quivers.continuous.Let], and
        [`Score`][quivers.continuous.Score] records.
    return_vars : tuple[str, ...]
        Name(s) of the bound variable(s) whose value(s) are
        the program output.
    params : tuple[str, ...] or None
        Named input parameters for product-domain programs.
        When set, the program input is split along the feature
        dimension and each component is pre-bound in the env.
    return_labels : tuple[str, ...] or None
        Optional labels for tuple return fields. When set, the
        output dict uses these labels as keys instead of the
        variable names. Length must match return_vars.
    effect_set : frozenset[str] or None
        The declared effect row (``Sample``, ``Score``, ``Marginal``,
        ``Pure``), or ``None`` when unannotated.

    Attributes
    ----------
    input_contract : ProgramEntry or None
        Checked external parameters and site metadata, when compiled from QVR.
    host_index_bounds : dict[str, tuple[IndexTerm, ...]]
        Bounds of finite axes indexed directly by each external datum. A run
        refuses negative and out-of-range indices before evaluating a gather.
    host_data_types : dict[str, TypeExpr]
        The checked type of each host datum the program reads by name,
        keyed by name. The DSL compiler fills it from the program's
        checked elaboration; a run refuses a supplied datum whose shape
        or element type does not inhabit its entry. Empty for a program
        built directly, whose data carry no checked contract.
    host_output_types : tuple[tuple[str, TypeExpr], ...]
        The checked type of each name the program returns, in return
        order. The DSL compiler fills it from the program's checked
        elaboration, and a host run refuses an output with no tensor form.
        Empty for a program built directly.
    host_held_types : dict[str, TypeExpr]
        The type the compiled runtime holds each host datum at that names
        an element of a finite type: the datum's checked type with each
        such element an ``Int``, its position. Filled by the DSL compiler;
        a datum absent from it is held at its checked type.
    host_data_shared : frozenset[str]
        The host data whose checked type leads with the plate of the
        draw they fill; each may also be supplied without that axis, as
        one value every row shares.
    host_data_notes : dict[str, str]
        For a host datum the program passes straight to a computation's
        parameter, a located note naming that call, which a refusal of
        the datum's shape carries. Filled by the DSL compiler.
    host_entry : NamedComputation or None
        The program's checked computation, which names and locates a
        refusal of a host datum read at its checked type. Filled by the
        DSL compiler; None for a program built directly.
    host_registry : KernelRegistry or None
        The checked module's declarations, at which a host datum of a
        declared type is read. Filled by the DSL compiler; None for a
        program built directly.
    site_plates : dict[str, tuple[tuple[str, int | None], ...]]
        The plates each draw or observe site ranges over, keyed by the
        site's name: one ``(plate, extent)`` pair per batch axis of the
        site, outermost first, the extent ``None`` where the program
        leaves it to its data. The DSL compiler fills it from the
        program's checked elaboration; a program built directly fills it
        by hand to subsample a plate with
        [`subsample`][quivers.effects.subsample]. A site absent from it
        is in no plate.

    Raises
    ------
    ValueError
        If a step binds no name, or two draws or observes bind the
        same name.
    """

    def __init__(
        self,
        domain: AnySpace,
        codomain: AnySpace,
        steps: Sequence[Step],
        return_vars: tuple[str, ...],
        params: tuple[str, ...] | None = None,
        return_labels: tuple[str, ...] | None = None,
        effect_set: frozenset[str] | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        self._return_vars = return_vars
        self._return_is_single = len(return_vars) == 1
        self._params = params
        self._return_labels = return_labels
        # The effect-row annotation. None when unannotated;
        # otherwise carries the declared capability set
        # (Sample / Score / Marginal / Pure) for introspection by
        # downstream inference / dispatch code.
        self.effect_set: frozenset[str] | None = effect_set
        self.host_data_types: dict[str, TypeExpr] = {}
        self.host_held_types: dict[str, TypeExpr] = {}
        self.host_output_types: tuple[tuple[str, TypeExpr], ...] = ()
        self._observed_host_inputs: frozenset[str] = frozenset()
        self.input_contract: ProgramEntry | None = None
        self.host_index_bounds: dict[str, tuple[IndexTerm, ...]] = {}
        self.host_data_shared: frozenset[str] = frozenset()
        self.host_data_notes: dict[str, str] = {}
        self.host_entry: NamedComputation | None = None
        self.host_registry: KernelRegistry | None = None
        self.site_plates: dict[str, tuple[tuple[str, int | None], ...]] = {}
        # The argument widths of each plated step, read from its
        # morphism's domain once: by step key, the morphism read and the
        # argument count, with the widths.
        self._plate_widths: dict[
            str, tuple[nn.Module, int, tuple[int | None, ...]]
        ] = {}
        # compute input component dimensions for param splitting
        if params is not None and len(params) > 1:
            self._param_dims = self._compute_component_dims(domain)
            self._param_is_continuous = self._compute_component_continuous(domain)

        else:
            self._param_dims = None
            self._param_is_continuous = None

        # Each draw's morphism registers as a named submodule so its
        # parameters are visible to optimizers.
        for step in steps:
            if not _bound_names(step):
                raise ValueError(f"{step.kind} step binds no name")
            if isinstance(step, Draw | Observe):
                key = step_key(step)
                if key in self._modules:
                    raise ValueError(
                        f"two {step.kind} steps bind {step.names[0]!r}; each "
                        f"draw or observe binds a name no other one does"
                    )
                if _runs_a_scan(step.morphism):
                    # Drawn as one opaque sample, the scan's per-position
                    # sites would be neither traced nor scored.
                    raise ValueError(
                        f"{step.kind} {step.names[0]!r} draws from a scan; "
                        f"bind it with a Scan step, which runs the step's "
                        f"sites as sites of this program"
                    )
                if _is_deterministic(step.morphism):
                    raise ValueError(
                        f"{step.kind} {step.names[0]!r} draws from "
                        f"{type(step.morphism).__name__}, a deterministic map, "
                        f"whose value is no random variable; bind the value with "
                        f"a Let step"
                    )
                # A backend-agnostic `Morphism` registers through its
                # parameter container, which keeps the morphism under
                # ``_morphism`` for `extract_morphism`.
                self.add_module(key, as_torch_module(step.morphism))
            elif isinstance(step, Call):
                self.add_module(f"_call_{step.name}", _check_call(step))
            elif isinstance(step, Scan):
                self.add_module(f"_scan_{step.name}", _check_scan(step))
                if isinstance(step.initial, nn.Parameter):
                    self.register_parameter(f"_scan_{step.name}_init", step.initial)
        self._steps: tuple[Step, ...] = tuple(steps)

    @property
    def steps(self) -> tuple[Step, ...]:
        """The program body, in order.

        Returns
        -------
        tuple[Step, ...]
            The records the program was built from.
        """
        return self._steps

    @property
    def steps_list_sites(self) -> bool:
        """Whether the steps list every site a run of the program reaches.

        Returns
        -------
        bool
            ``True``: each draw or observe step is a site. A program whose
            body is not a table of steps says otherwise, and its sites are
            read from a run.
        """
        return True

    @property
    def potential_sites(self) -> frozenset[str]:
        """The trace names of the scores that are potentials of the prior.

        Returns
        -------
        frozenset[str]
            The name of every score step whose role is ``"potential"``,
            through calls and scans; a tempered posterior counts these with
            the prior, and every other score with the likelihood.
        """
        found: set[str] = set()
        pending: list[MonadicProgram] = [self]
        while pending:
            program = pending.pop()
            for step in program.steps:
                if isinstance(step, Score) and step.role == "potential":
                    found.add(step.name)
                elif isinstance(step, Call) and isinstance(
                    step.program, MonadicProgram
                ):
                    pending.append(step.program)
                elif isinstance(step, Scan) and isinstance(step.step, MonadicProgram):
                    pending.append(step.step)
        return frozenset(found)

    @property
    def no_steps(self) -> str | None:
        """Why the program's body is not a list of steps, when it is not.

        Returns
        -------
        str | None
            ``None``: `steps` is the whole body. A program run another way
            says why, and a question only steps answer is refused with it.
        """
        return None

    def overrides_joint(self) -> bool:
        """Whether something replaces the joint density the program states.

        Returns
        -------
        bool
            ``True`` when an instance or a subclass gives the program another
            ``log_joint``, whose factors and normalizing constant nothing
            declares.
        """
        return "log_joint" in vars(self) or (
            type(self).log_joint is not MonadicProgram.log_joint
        )

    def has_plates(self) -> bool:
        """Whether a draw or observation a run reaches ranges over a plate.

        Returns
        -------
        bool
            ``True`` when a draw or observation of the program, or of a
            program it calls or scans, is plated.
        """
        return any(
            program.has_plates()
            if step is None
            else isinstance(program.step_module(step), PlateDraw | VectorisedObserve)
            for program, step in self._reached()
        )

    def site_names(self) -> frozenset[str]:
        """The variables a run draws or observes one at a time.

        Returns
        -------
        frozenset[str]
            The name of every draw or observation that binds one name, those
            of the programs this one calls and scans included.
        """
        return frozenset(self._site_modules())

    def site_support(self, name: str) -> _constraints.Constraint | None:
        """The support of the law a site is drawn from or scored under.

        Parameters
        ----------
        name : str
            One of `site_names`.

        Returns
        -------
        torch.distributions.constraints.Constraint | None
            The support; ``None`` when the law states none before its
            parameters are known.

        Raises
        ------
        KeyError
            If no site has that name.
        """
        support = getattr(self._site_modules()[name], "support", None)
        if not isinstance(support, _constraints.Constraint):
            return None
        return None if _constraints.is_dependent(support) else support

    def _site_modules(self) -> dict[str, nn.Module]:
        """The module of each site that binds one name.

        Returns
        -------
        dict[str, nn.Module]
            The modules by name, a site of this program before one of the
            same name in a program it runs.
        """
        found: dict[str, nn.Module] = {}
        for program, step in self._reached():
            if step is None:
                found = {**program._site_modules(), **found}
            elif len(step.names) == 1:
                found[step.names[0]] = program.step_module(step)
        return found

    def _reached(
        self,
    ) -> Iterator[tuple[MonadicProgram, Draw | Observe | None]]:
        """The program's draws and observations, and the programs it runs.

        Yields
        ------
        tuple[MonadicProgram, Draw | Observe | None]
            This program with each of its own draw and observe steps, and
            each program a call or a scan runs, with ``None``.
        """
        for step in self.steps:
            if isinstance(step, Draw | Observe):
                yield self, step
            elif isinstance(step, Call | Scan):
                inner = step.program if isinstance(step, Call) else step.step
                if isinstance(inner, MonadicProgram):
                    yield inner, None

    def step_module(self, step: Draw | Observe) -> nn.Module:
        """The registered module a draw or observe step applies.

        For a [`ContinuousMorphism`][quivers.continuous.ContinuousMorphism]
        this is the morphism itself; for a backend-agnostic
        [`Morphism`][quivers.core.Morphism] it is the parameter container
        [`as_torch_module`][quivers.core.as_torch_module] wraps it in.

        Parameters
        ----------
        step : Draw | Observe
            One of the program's steps.

        Returns
        -------
        nn.Module
            The submodule the program registered for the step.

        Raises
        ------
        KeyError
            If the program registered no module for the step.
        """
        module = self._modules[step_key(step)]
        if module is None:
            raise KeyError(step_key(step))
        return module

    @staticmethod
    def _compute_component_dims(space: AnySpace) -> list[int]:
        """Compute per-component feature dimensions for a product space.

        Parameters
        ----------
        space : AnySpace
            A product space (ProductSet or similar).

        Returns
        -------
        list[int]
            Feature dimensions for each component.
        """
        if isinstance(space, (ProductSet, ProductSpace)):
            dims = []

            for c in space.components:
                if isinstance(c, ContinuousSpace):
                    dims.append(c.dim)

                else:
                    # discrete FinSet component: 1 dimension (index)
                    dims.append(1)

            return dims

        # non-product: single component
        if isinstance(space, ContinuousSpace):
            return [int(space.dim)]

        return [1]

    @staticmethod
    def _compute_component_continuous(space: AnySpace) -> list[bool]:
        """Determine which components of a product space are continuous.

        Parameters
        ----------
        space : AnySpace
            A product space.

        Returns
        -------
        list[bool]
            True for continuous components, False for discrete.
        """
        if isinstance(space, (ProductSet, ProductSpace)):
            return [isinstance(c, ContinuousSpace) for c in space.components]

        return [isinstance(space, ContinuousSpace)]

    def _check_domain_input(self, x: torch.Tensor) -> None:
        """Check the input before the reference run maps over its rows."""
        if not isinstance(self.domain, FinSet):
            return
        for step in self._steps:
            if not isinstance(step, Draw | Observe) or step.args is not None:
                continue
            if not isinstance(step, Observe) or step.law is None:
                self._check_domain_element(step, x)

    def _check_domain_element(self, spec: Draw | Observe, x: torch.Tensor) -> None:
        """Check that a step reading the program's input gets one element.

        A step drawn from a morphism over the program's finite domain
        reads the input as one element of that set per run: a ``(B,)``
        tensor of element indices, or ``(B, 1)``. A morphism that reads
        a sequence (a scan, or a sequence function) reads ``(B, T)``
        instead. Any other input is no element of the domain, and
        reading it would hand the morphism's network a row of several
        elements.

        Parameters
        ----------
        spec : Draw | Observe
            The step.
        x : torch.Tensor
            The program's input.

        Raises
        ------
        ValueError
            If the step's morphism reads the program's finite domain and
            the input is not one index per run, or an index lies outside
            the set.
        """
        domain = self.domain
        morph = self._modules.get(step_key(spec))
        if (
            not isinstance(domain, FinSet)
            or morph is None
            or not isinstance(morph, ContinuousMorphism)
            or morph.domain != domain
            or any(
                isinstance(module, ScanMorphism | SequenceFunction)
                for module in morph.modules()
            )
        ):
            return
        names = ", ".join(spec.names)
        if x.dim() > 2 or (x.dim() == 2 and int(x.shape[1]) != 1):
            raise ValueError(
                f"the step binding {names!r} reads the program's input as one "
                f"element of its domain, a finite set of {domain.cardinality} "
                f"elements, so an input of B runs is a tensor of element "
                f"indices of shape (B,) or (B, 1); got an input of shape "
                f"{tuple(x.shape)}"
            )
        if x.numel() and not x.is_floating_point():
            demand(
                (x >= 0) & (x < domain.cardinality),
                lambda: ValueError(
                    f"the step binding {names!r} reads the program's input as one "
                    f"element of a finite set of {domain.cardinality} elements "
                    f"indexed from 0, and the input holds indices from "
                    f"{-int(largest(-x, 0.0))} to {int(largest(x, 0.0))}"
                ),
            )

    def _resolve_input(
        self,
        spec: Draw | Observe,
        x: torch.Tensor,
        env: dict[str, torch.Tensor],
        carries: Callable[[str], bool] | None = None,
    ) -> torch.Tensor:
        """Resolve the input tensor for a draw step.

        The input `_input_parts` resolves, a family's parameters packed
        by [`stack_parameters`][quivers.continuous.parameter_parts.stack_parameters].

        Parameters
        ----------
        spec : Draw | Observe
            The step.
        x : torch.Tensor
            The raw program input.
        env : dict[str, torch.Tensor]
            Current variable environment.
        carries : Callable[[str], bool] | None
            Whether a binding leads with the run axis, which a gathered
            argument indexes past.

        Returns
        -------
        torch.Tensor
            Input tensor for the morphism.
        """
        resolved = self._input_parts(spec, x, env, carries)
        if isinstance(resolved, torch.Tensor):
            return resolved
        parts, ranks, dims = resolved
        return stack_parameters(parts, ranks, dims)

    def _input_parts(
        self,
        spec: Draw | Observe,
        x: torch.Tensor,
        env: dict[str, torch.Tensor],
        carries: Callable[[str], bool] | None = None,
    ) -> torch.Tensor | ParameterParts:
        """Resolve a draw step's input, a family's parameters as parts.

        Parameters
        ----------
        spec : Draw | Observe
            The step.
        x : torch.Tensor
            The raw program input.
        env : dict[str, torch.Tensor]
            Current variable environment.
        carries : Callable[[str], bool] | None
            Whether a binding leads with the run axis, which a gathered
            argument indexes past.

        Returns
        -------
        torch.Tensor | ParameterParts
            The input tensor for the morphism; or, for a morphism that
            declares one value per parameter, the parameters as parts,
            which [`stack_parameters`][quivers.continuous.parameter_parts.stack_parameters]
            packs into that tensor.
        """
        if isinstance(spec, Observe) and spec.law is not None:
            # The law reads the environment itself.
            return x
        if spec.args is None:
            self._check_domain_element(spec, x)
            return x

        # The arguments stack along the feature dimension. When the
        # morphism declares per-parameter event ranks and dims (an
        # inline distribution), the stacking interprets each argument by
        # its declared role rather than guessing from tensor rank: a
        # rank-0 position is a per-row scalar; a rank->=1 position is a
        # vector feature of its declared dim, arriving either as a
        # shared ``(D,)`` vector or a per-row ``(N, D)`` block.
        # Any other single argument passes through, promoted to a column
        # when it is a rank-1 float.
        parts = [_lookup_arg(env, a, carries) for a in spec.args]
        morph = self._modules.get(step_key(spec))
        if carries is not None and isinstance(morph, PlateDraw | VectorisedObserve):
            # A plate's parameters are read along its rows within one
            # run: the run axis a value carries is not one of its rows.
            # A value holding one event of its domain factor is a single
            # input every row shares, and keeps its leading axis.
            widths = self._plate_argument_widths(spec, morph, len(parts))
            parts = [
                part
                if not _arg_carries(arg, carries)
                or (width is not None and _first_run(part).numel() == width)
                else _first_run(part)
                for part, arg, width in zip(parts, spec.args, widths, strict=True)
            ]
            carries = None
        parameter_family = morph.family if isinstance(morph, PlateDraw) else morph
        event_ranks = getattr(parameter_family, "_param_event_ranks", None)
        param_spec = getattr(parameter_family, "_param_spec", None)
        if event_ranks is not None and param_spec is not None:
            packed_family = getattr(parameter_family, "_family", parameter_family)
            integer_parameters = getattr(
                packed_family,
                "_param_integers",
                (),
            )
            if integer_parameters:
                variables = iter(parts)
                for position, ((kind, _), integer) in enumerate(
                    zip(param_spec, integer_parameters, strict=True)
                ):
                    if kind == "var":
                        value = next(variables)
                        validate = getattr(packed_family, "validate_parameter", None)
                        if validate is not None:
                            validate(position, value)
                        elif integer:
                            _check_trial_count_source(value)
            var_ranks = tuple(
                event_ranks[i] for i, (k, _) in enumerate(param_spec) if k == "var"
            )
            var_dims = tuple(
                None if v is None else int(v) for k, v in param_spec if k == "var"
            )
            if len(var_ranks) == len(parts):
                if carries is not None:
                    # A vector parameter is read at one run's layout:
                    # the run axis a value carries is not a row of it.
                    parts = [
                        _first_run(part)
                        if rank >= 1 and _arg_carries(arg, carries)
                        else part
                        for part, rank, arg in zip(
                            parts, var_ranks, spec.args, strict=True
                        )
                    ]
                return (tuple(parts), var_ranks, var_dims)
        if len(parts) == 1:
            return self._promote_rank(parts[0])
        return self._stack_tensors(parts)

    def _plate_argument_widths(
        self, spec: Draw | Observe, morphism: PlateDraw | VectorisedObserve, count: int
    ) -> tuple[int | None, ...]:
        """The event width of each argument a plated step's morphism reads.

        The widths depend only on the morphism's domain, so they are read
        once per step and morphism; a step whose registered morphism is
        replaced reads its new domain.

        Parameters
        ----------
        spec : Draw | Observe
            The step.
        morphism : PlateDraw | VectorisedObserve
            The morphism registered for it.
        count : int
            How many arguments the step passes.

        Returns
        -------
        tuple[int | None, ...]
            `_argument_widths` of the morphism's domain.
        """
        key = step_key(spec)
        cached = self._plate_widths.get(key)
        if cached is not None and cached[0] is morphism and cached[1] == count:
            return cached[2]
        widths = _argument_widths(morphism.domain, count)
        self._plate_widths[key] = (morphism, count, widths)
        return widths

    @staticmethod
    def _stack_params(
        parts: list[torch.Tensor],
        event_ranks: tuple[int, ...],
        dims: tuple[int | None, ...],
    ) -> torch.Tensor:
        """Stack inline-distribution parameters into a single input.

        See [`stack_parameters`][quivers.continuous.parameter_parts.stack_parameters].

        Parameters
        ----------
        parts : list[torch.Tensor]
            The parameters, in order.
        event_ranks : tuple[int, ...]
            The event rank of each.
        dims : tuple[int | None, ...]
            The declared per-row width of each.

        Returns
        -------
        torch.Tensor
            The packed input.
        """
        return stack_parameters(parts, event_ranks, dims)

    @staticmethod
    def _promote_rank(t: torch.Tensor) -> torch.Tensor:
        """Promote a rank-1 continuous tensor to ``(batch, 1)``.

        Integer tensors (which feed ``nn.Embedding`` lookups in
        ``_LookupSource``) are returned unchanged so discrete program
        inputs continue to index correctly.

        Parameters
        ----------
        t : torch.Tensor
            Tensor to promote.

        Returns
        -------
        torch.Tensor
            ``t.unsqueeze(-1)`` if ``t`` is a 1-D floating-point tensor,
            otherwise ``t`` unchanged.
        """
        if t.dtype in (
            torch.long,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
            torch.bool,
        ):
            return t
        if t.dim() == 1:
            return t.unsqueeze(-1)
        return t

    @staticmethod
    def _stack_tensors(parts: list[torch.Tensor]) -> torch.Tensor:
        """Stack tensors along feature dimension.

        Handles 1D (discrete, shape ``(batch,)``) and 2D (continuous,
        shape ``(batch, d)``) tensors by unsqueezing 1D tensors before
        concatenation, and broadcasts scalar / size-1 leading dims
        against the maximum batch size present in the input list.
        The size-1 broadcast covers the hierarchical-model case where
        a scalar latent (e.g. ``sigma``) is concatenated with a
        per-row tensor (e.g. ``mu``) ahead of an indexed observe.

        Parameters
        ----------
        parts : list[torch.Tensor]
            Tensors to stack.

        Returns
        -------
        torch.Tensor
            Concatenated tensor along dim=-1.
        """
        dtype = _parameter_dtype(parts)
        expanded = []
        for p in parts:
            if p.dim() == 0:
                expanded.append(p.reshape(1, 1).to(dtype))
            elif p.dim() == 1:
                expanded.append(p.unsqueeze(-1).to(dtype))
            else:
                expanded.append(p.to(dtype))

        batch = max(t.shape[0] for t in expanded)
        broadcast = []
        for t in expanded:
            if t.shape[0] == batch:
                broadcast.append(t)
            elif t.shape[0] == 1:
                broadcast.append(t.expand(batch, *t.shape[1:]))
            else:
                raise RuntimeError(
                    f"_stack_tensors: incompatible batch sizes "
                    f"{[t.shape[0] for t in expanded]}; expected each to be "
                    f"1 (scalar) or {batch} (per-row)"
                )

        return torch.cat(broadcast, dim=-1)

    def _bind_result(
        self,
        spec: Draw | Observe,
        result: torch.Tensor | dict[str, torch.Tensor],
        env: dict[str, torch.Tensor],
    ) -> None:
        """Bind the morphism result to variable(s) in the env.

        Parameters
        ----------
        spec : Draw | Observe
            The step.
        result : torch.Tensor or dict[str, torch.Tensor]
            The morphism output. A dict for tuple-returning
            sub-programs.
        env : dict[str, torch.Tensor]
            Variable environment (mutated in place).
        """
        if len(spec.names) == 1:
            # simple binding
            if isinstance(result, dict):
                # sub-program returned dict but we're binding to single var
                # — shouldn't happen if types are correct
                env[spec.names[0]] = result  # type: ignore[assignment]

            else:
                env[spec.names[0]] = result

        else:
            # destructuring: unpack dict from sub-program
            if isinstance(result, dict):
                for var_name in spec.names:
                    env[var_name] = result[var_name]

            else:
                # tensor result from product-codomain morphism: split
                # along feature dim
                morph = self._modules[step_key(spec)]
                assert morph is not None
                morph_cm = cast(ContinuousMorphism, morph)
                dims = self._compute_component_dims(morph_cm.codomain)
                splits = torch.split(result, dims, dim=-1)

                for var_name, chunk in zip(spec.names, splits):
                    env[var_name] = chunk.squeeze(-1) if chunk.shape[-1] == 1 else chunk

    @property
    def observed_names(self) -> set[str]:
        """The names the program's observations are supplied under.

        Returns
        -------
        set[str]
            The names of the program's ``observe`` steps, with those of
            the programs its [`Call`][quivers.continuous.Call] and
            [`Scan`][quivers.continuous.Scan] steps run in place.
        """
        names: set[str] = set()
        for spec in self._steps:
            if isinstance(spec, Observe):
                names.update(spec.names)
            elif isinstance(spec, Call):
                names |= _check_call(spec).observed_names
            elif isinstance(spec, Scan):
                names |= _check_scan(spec).observed_names
        return names

    def rsample(  # type: ignore[override]
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
        observations: Mapping[str, GivenValue] | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Run the program forward, returning the designated output(s).

        The program runs on the reference machine under the active
        handler stack, so a `clamp`, `do`, or `trace` in scope applies
        to the draws the run makes.

        Parameters
        ----------
        x : torch.Tensor
            Program input. Its ``B`` rows are ``B`` independent runs of
            the program, whose outputs stack along a leading run axis
            (ahead of a plated value's rows).
        sample_shape : torch.Size
            Additional leading sample dimensions; each element is one
            independent run of the program.
        observations : Mapping[str, GivenValue] or None
            Values to clamp observed variables to, keyed by variable
            name, together with any host data the steps read by name:
            a tensor, or a structured datum as parsed JSON.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor]
            The value of the return variable(s). Returns a tensor
            for single-variable returns, or a dict keyed by variable
            name for tuple returns.
        """
        return _evaluator().sample_program(self, x, sample_shape, observations)

    def _apply_categorical_morphism(
        self,
        morph,
        inp: torch.Tensor,
        batch: int,
    ) -> torch.Tensor:
        """Apply a V-enriched `Morphism` to a batched input
        tensor as a deterministic step.

        The morphism's tensor has shape ``(*dom.shape, *cod.shape)``
        with values in the algebra's lattice. For a batched input
        ``inp`` of shape ``(batch, *dom.shape)``, the V-enriched
        action is the algebra tensor product followed by join over
        the domain axes — equivalent to a matrix-vector contraction
        when the algebra is product-fuzzy / Markov / boolean. We
        delegate that contraction to the active algebra's
        ``composition_kernel`` so a single deterministic-bind path
        handles every supported algebra uniformly.
        """
        m_tensor = morph.tensor
        # Broadcast inp to (batch, *dom.shape). For a one-hot input
        # of shape (batch,) into a finite domain, treat the values
        # as integer indices and gather the corresponding rows.
        dom_shape = tuple(morph.domain.shape)
        cod_shape = tuple(morph.codomain.shape)
        if inp.dim() == 1 or (inp.dim() == 2 and inp.shape[-1] == 1):
            idx = inp.reshape(-1).to(torch.long)
            if idx.numel() != batch:
                idx = idx[:batch] if idx.numel() > batch else idx.expand(batch)
            # m_tensor has shape (*dom_shape, *cod_shape). Index
            # selecting the first len(dom_shape) axes by `idx` gives
            # (batch, *cod_shape). For a single-axis domain this is
            # m_tensor[idx]; for multi-axis we treat each component
            # of idx separately (and require dom_shape to be
            # 1-axis for the simple gather path).
            if len(dom_shape) == 1:
                return m_tensor[idx]
            # Multi-axis: contract by einsum below.
            raise RuntimeError(
                "deterministic V-Cat step: integer-indexed input "
                f"only supported for 1-axis domains; got {dom_shape}"
            )
        # General contraction via einsum: input has shape
        # (batch, *dom.shape), m has shape (*dom.shape, *cod.shape).
        in_letters = "".join(chr(ord("a") + i) for i in range(len(dom_shape)))
        out_letters = "".join(
            chr(ord("a") + len(dom_shape) + j) for j in range(len(cod_shape))
        )
        eq = f"...{in_letters},{in_letters}{out_letters}->...{out_letters}"
        return torch.einsum(eq, inp, m_tensor)

    def has_conditional_density(self) -> bool:
        """No: a program's density at its output marginalizes its draws.

        [`log_prob`][quivers.continuous.programs.MonadicProgram.log_prob]
        raises for exactly this reason, and a caller choosing between
        constructions reads the answer here rather than by catching
        that raise.
        [`log_joint`][quivers.continuous.programs.MonadicProgram.log_joint]
        is the exact route: it scores the draws themselves, given
        values for all of them.
        """
        return False

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Log-probability is not supported for monadic programs.

        Computing log p(y | x) for a monadic program requires
        marginalizing over all intermediate variables, which is
        intractable in general. Use ``rsample`` for forward sampling
        and condition via score function estimators or variational
        methods.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError(
            "log_prob is not supported for monadic programs; "
            "computing p(y | x) requires marginalizing over all "
            "intermediate draws, which is intractable in general. "
            "use rsample() for forward sampling."
        )

    def log_joint(
        self,
        x: torch.Tensor,
        intermediates: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Joint log-density given all intermediate values.

        When all intermediate variables are observed (e.g. during
        inference with HMC/NUTS), computes the joint log-density:

            log p(x_1, ..., x_n | input) = sum_i log p(x_i | pa(x_i))

        where pa(x_i) is the parent variable of step i (either the
        program input or a previously drawn variable). The program
        runs on the reference machine with every draw conditioned on
        its given value, under the active handler stack, so the joint
        is the one [`trace`][quivers.inference.trace.trace] reports.

        An input of ``B`` rows is ``B`` independent runs of the whole
        program, and the joint is one number per run; the joint of all
        the runs is the sum of the result. The rows the program
        observes come from its data and its plates, not from the input,
        so a program whose observations live in a plate is scored on a
        one-row input.

        The runs are scored together, each equal to its own score up to
        rounding, when every step declares that it can be evaluated at
        many positions, none draws at random, no host datum is given per
        run, and no handler on the stack does more than fix sites. Otherwise they are scored
        one by one.

        Parameters
        ----------
        x : torch.Tensor
            Program input, one row per run.
        intermediates : dict[str, torch.Tensor]
            Values for ALL bound variables (keyed by variable name
            or by return label if labels are set), together with any
            host data the steps read by name. A value is given either
            once per run, along a leading axis of length ``B``, or once
            for every run to share.

        Returns
        -------
        torch.Tensor
            The joint log-density of each run, shape ``(B,)``.

        Raises
        ------
        KeyError
            If a draw the program makes is given no value.
        """
        return _evaluator().log_joint(self, x, intermediates)

    def __repr__(self) -> str:
        parts = []

        for s in self._steps:
            if isinstance(s, Score):
                parts.append(f"score {s.name} = {s.score}")
            elif isinstance(s, Call):
                parts.append(f"let {s.name} <- call({', '.join(s.args)})")
            elif isinstance(s, Scan):
                source = s.source if s.source is not None else "input"
                parts.append(f"let {s.name} = scan({source})")
            elif isinstance(s, Let):
                parts.append(f"let {s.name} = {s.value}")
            elif isinstance(s, Draw | Observe):
                names: tuple[str, ...] = s.names
                lhs = f"({','.join(names)})" if len(names) > 1 else names[0]
                rhs = step_key(s).removeprefix("_step_")
                if s.args:
                    rhs += f"({', '.join(_argument_text(a) for a in s.args)})"
                parts.append(f"{s.kind} {lhs} ~ {rhs}")

        steps = ", ".join(parts)
        if self._return_labels and not self._return_is_single:
            ret_parts = [
                f"{l}: {v}" for l, v in zip(self._return_labels, self._return_vars)
            ]
            ret = f"({', '.join(ret_parts)})"

        elif not self._return_is_single:
            ret = f"({', '.join(self._return_vars)})"

        else:
            ret = self._return_vars[0]
        params = f"({', '.join(self._params)})" if self._params else ""
        return (
            f"MonadicProgram{params}({self.domain!r} -> {self.codomain!r}, "
            f"[{steps}] -> {ret})"
        )


__all__ = [
    "GivenValue",
    "HostDatum",
    "MonadicProgram",
    "step_key",
]
