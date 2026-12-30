"""Running a `MonadicProgram` on the reference machine under a handler stack.

`run_program` encodes the program as a kernel computation, installs the
handlers on the thread-local stack as lexical handlers of the program's
``random`` and ``score`` instances, serves the program's host steps
through ``Compute`` handlers over torch, and evaluates the whole on the
reference machine. The value it returns is the program's output;
handlers accumulate state on the side. A caller that wants a `Trace`
stacks a `TraceHandler` before `run_program` and reads its ``trace``
attribute afterwards; the thin `quivers.inference.trace.trace` wrapper
does exactly this.

The nesting of the installed handlers, outermost first, is fixed by the
kernel's rules rather than by the order of the stack alone: the run's
score accumulator, then every stack handler of the ``score`` instance in
stack order, then the default scoring draw and the run's observations,
then every stack handler of the ``random`` instance in stack order, then
the parameter store with every stack handler of the ``param`` instance
inside it, then the host steps. A density is a ``Score.add`` the answering
handler emits outward, so a score transformer anywhere on the stack
reaches every site, and an inner ``random`` handler sees the answer an
outer one gives.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Iterator, Mapping
from functools import partial
from typing import TypeIs, cast

import torch

from quivers._positions import evaluating, lift, map_positions, map_runs
from quivers.continuous.inline import literal_dtype_for
from quivers.continuous.literal_precision import literal_precision
from quivers.continuous.marginal import MarginalizedResponse
from quivers.continuous.morphisms import ContinuousMorphism, MarginalizedFactor
from quivers.continuous.parameter_parts import stack_parameters
from quivers.core.morphisms import extract_morphism
from quivers.continuous.plate import PlateDraw, VectorisedObserve
from quivers.continuous.spaces import ContinuousSpace
from quivers.continuous.program_steps import Call as CallStep
from quivers.continuous.program_steps import (
    Draw,
    Indexed,
    Let,
    Observe,
    ResponseLaw,
    RunConditions,
    Scan,
    Score,
)
from quivers.continuous.programs import _lookup_arg

from quivers.continuous.programs import GivenValue, MonadicProgram
from quivers.effects._input_components import split_components
from quivers.effects.base import (
    Contribution,
    EffectHandler,
    Installation,
    RunContext,
    _handler_stack,
    fixed_site_values,
    handle_chain,
    run_entry_of,
)
from quivers.effects.batching import batching_obstacles, draws_at_random
from quivers.effects.checked_program import CheckedProgram
from quivers.effects.host_layout import (
    ValueRanges,
    check_input,
    host_entry,
    input_owner,
    input_refusal,
    nested_arrays,
    numbers_tensor,
    rendered_shape,
    structured_layout,
    structured_shape,
)
from quivers.effects.program_module import (
    INPUT_NAME,
    SCAN_POSITION,
    SCAN_SEQUENCE,
    SCAN_STATES,
    HostStep,
    ProgramKernel,
    derived_bindings,
    once_sites,
    program_kernel,
    scanned_sites,
)
from quivers.effects.sites import TorchSampleable
from quivers.effects.subsample import site_plates, subsampled_rows
from quivers.effects.trace_handler import TraceHandler
from quivers.qiec.builtins import (
    PARAM_GET,
    ExtraValuePolicy,
    MissingValuePolicy,
    compute_handler,
    condition_handler,
    draw_scoring_handler,
    param_handler,
    score_handler,
)
from quivers.qiec.effects import EffectRequest, EffectRow, HandlerDef
from quivers.qiec.execution import host_argument
from quivers.qiec.host_values import (
    HostValueError,
    host_observations,
    typed_host_value,
)
from quivers.qiec.axes import element_ordinal, product_components
from quivers.qiec.numbers import NumberDomain, NumberKind, host_index, number_kind
from quivers.qiec.evaluator import (
    ClauseContext,
    Evaluator,
    RuntimeAttachments,
    RuntimeConstructor,
    RuntimeInjection,
    RuntimeRecord,
    RuntimeRequest,
    RuntimeVariant,
    element_tree,
)
from quivers.qiec.identifiers import SiteProvenance, SourceOrigin
from quivers.qiec.kinds import NAT
from quivers.qiec.module import NamedComputation, NamedEffectInstance, QiecModule
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.terms import (
    Call,
    LiteralValue,
    Local,
    Perform,
    Var,
)
from quivers.stochastic.agenda import ChartView, CorpusChart
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    IndexLiteral,
    IndexProduct,
    IndexTerm,
    IndexVariable,
    RecordType,
    TypeExpr,
    evaluate_index,
    fin_extent,
    fin_type,
    index_variables,
    render_static,
)
from quivers.qiec.identifiers import ComputationId, EffectInstanceId
from quivers.qiec.effects import ComputationType
from quivers.qiec.module import KernelRegistry, validate_module
from quivers.effects.program_module import SOURCE_PROTOCOL

#: The name of the wrapper computation a run evaluates.
RUN = "__run"

type HostValue = (
    torch.Tensor
    | int
    | float
    | bool
    | str
    | TorchSampleable
    | RuntimeConstructor
    | RuntimeInjection
    | tuple[HostValue, ...]
    | list[HostValue]
    | None
)
"""A value a host step produces or consumes: a tensor, a number, a
string, a sampleable, ``None``, a data value of the erased core (a
constructor value whose fields are such values, or an element of a
positional sum whose summand's element is one), a tuple of such values
(a product), or a list of them (a collection whose items have no tensor
form)."""

_DISCRETE_DTYPES: dict[NumberKind, torch.dtype] = {
    "integer": torch.long,
    "truth": torch.bool,
}
"""The tensor dtype an integer and a truth value inside a structured datum
take. A real has none of its own, and takes the working precision of the run."""

type CompiledDatum = GivenValue | tuple[CompiledDatum, ...] | list[CompiledDatum]
"""A given value in the form the compiled runtime reads: a record as the
tuple of its fields, a product as the tuple of its components, a tensor of
items that are not numbers as the list of its items."""

type RunValue = torch.Tensor | tuple[RunValue, ...]
"""A let or score value computed from one run's bindings: a tensor or a
tuple of them."""


def host_value(value: object) -> TypeIs[HostValue]:
    """Whether a value is one a host step may produce or consume.

    Parameters
    ----------
    value : object
        The value.

    Returns
    -------
    bool
        True for tensors, numbers, strings, sampleables, ``None``,
        constructor values whose fields are such values, elements of a
        positional sum whose summand's element is one, and tuples and
        lists of such values. The kernel checks the terms statically; the
        host convention is that every tensor carries the batch axis in
        front of the shape its type names.
    """
    if isinstance(value, tuple | list):
        return all(host_value(item) for item in value)
    if isinstance(value, RuntimeConstructor):
        return all(host_value(field) for field in value.fields)
    if isinstance(value, RuntimeInjection):
        return host_value(value.payload)
    return value is None or isinstance(
        value, torch.Tensor | int | float | bool | str | TorchSampleable
    )


class _Method(torch.nn.Module):
    """A module whose forward calls a named method of an inner module.

    ``torch.func.functional_call`` substitutes parameters for a forward
    pass only; routing a method through a forward lets a morphism's
    ``rsample`` or ``log_prob`` run under substituted parameters.

    Parameters
    ----------
    inner : ContinuousMorphism
        The morphism whose methods are called.
    """

    def __init__(self, inner: ContinuousMorphism) -> None:
        super().__init__()
        self.inner = inner

    def forward(
        self,
        method: str,
        *arguments: torch.Tensor,
        **options: torch.Tensor | None,
    ) -> torch.Tensor:
        """Call a method of the inner module.

        Parameters
        ----------
        method : str
            The method's name.
        *arguments : torch.Tensor
            Its arguments.
        **options : torch.Tensor or None
            Its keyword arguments.

        Returns
        -------
        torch.Tensor
            What the method returned.
        """
        return getattr(self.inner, method)(*arguments, **options)


class _ParameterizedMorphism(ContinuousMorphism):
    """A morphism run under parameters a ``Param`` handler supplied.

    Parameters
    ----------
    inner : ContinuousMorphism
        The morphism.
    parameters : Mapping[str, torch.Tensor]
        The values to run it under, by the morphism's own parameter
        names.
    """

    def __init__(
        self, inner: ContinuousMorphism, parameters: Mapping[str, torch.Tensor]
    ) -> None:
        super().__init__(inner.domain, inner.codomain)
        self._inner = inner
        self._method = _Method(inner)
        self._values = {f"inner.{name}": value for name, value in parameters.items()}

    def _call(
        self,
        method: str,
        *arguments: torch.Tensor,
        **options: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run one method of the inner morphism under the supplied parameters.

        Parameters
        ----------
        method : str
            The method's name.
        *arguments : torch.Tensor
            Its arguments.
        **options : torch.Tensor or None
            Its keyword arguments.

        Returns
        -------
        torch.Tensor
            What the method returned.
        """
        return torch.func.functional_call(
            self._method, self._values, (method, *arguments), options
        )

    def rsample(  # type: ignore[override]
        self, x: torch.Tensor, sample_shape: torch.Size = torch.Size()
    ) -> torch.Tensor:
        """Draw under the supplied parameters.

        Parameters
        ----------
        x : torch.Tensor
            The input.
        sample_shape : torch.Size
            Extra sample dimensions, which the inner morphism interprets.

        Returns
        -------
        torch.Tensor
            The draw.
        """
        if sample_shape:
            return self._call("rsample", x, torch.as_tensor(tuple(sample_shape)))
        return self._call("rsample", x)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Score under the supplied parameters.

        Parameters
        ----------
        x : torch.Tensor
            The input.
        y : torch.Tensor
            The value scored.

        Returns
        -------
        torch.Tensor
            The log density.
        """
        return self._call("log_prob", x, y)

    def log_prob_rows(
        self, x: torch.Tensor, y: torch.Tensor, *rows: torch.Tensor
    ) -> torch.Tensor:
        """Score a subset of a plate's rows under the supplied parameters.

        Parameters
        ----------
        x : torch.Tensor
            The input.
        y : torch.Tensor
            The value scored.
        *rows : torch.Tensor
            One index per plate axis, as the inner morphism's
            ``log_prob_rows`` reads them.

        Returns
        -------
        torch.Tensor
            The log density of the kept rows.
        """
        return self._call("log_prob_rows", x, y, *rows)

    def score_dependencies(self) -> tuple[torch.Tensor, ...]:
        """Return the live parameter overrides used by density evaluation.

        Returns
        -------
        tuple[torch.Tensor, ...]
            Runtime parameter values, including tensors not registered on
            the original morphism, which retain zero-score gradients.
        """
        return tuple(self._values.values())

    def log_prob_pointwise(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        counted: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Read raw row densities under the supplied parameter values.

        Parameters
        ----------
        x : torch.Tensor
            The input.
        y : torch.Tensor
            The value scored.
        counted : torch.Tensor or None
            Whether each density counts; one that does not is zero and is not
            evaluated.

        Returns
        -------
        torch.Tensor
            The densities of the rows.
        """
        if not callable(getattr(self._inner, "log_prob_pointwise", None)):
            return self._call("log_prob", x, y)
        return self._call("log_prob_pointwise", x, y, counted=counted)

    def log_prob_pointwise_rows(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *rows: torch.Tensor,
        counted: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Read selected raw row densities under the supplied parameters.

        Parameters
        ----------
        x : torch.Tensor
            The input.
        y : torch.Tensor
            The value scored.
        *rows : torch.Tensor
            One index per plate axis.
        counted : torch.Tensor or None
            Whether each density counts; one that does not is zero and is not
            evaluated.

        Returns
        -------
        torch.Tensor
            The densities of the kept rows.
        """
        return self._call("log_prob_pointwise_rows", x, y, *rows, counted=counted)

    def log_prob_event(self, x, y, event):
        """Score recorded events under the current parameter overrides.

        Parameters
        ----------
        x : Tensor
            Resolved response-family parameters, shared or one row per observation.
        y : Tensor or None
            Observed values or censoring endpoints; None uses the registered response.
        event : dict[str, object] or None
            Bound recording roles and sampling bounds; None requests ordinary response scoring.

        Returns
        -------
        Tensor
            Recorded-event log likelihoods under the method's row and event reductions.
        """
        return self._call("log_prob_event", x, y, event)

    def log_prob_pointwise_event(self, x, y, event, *, counted=None):
        """Read event scores per row under parameter overrides.

        Parameters
        ----------
        x : Tensor
            Resolved response-family parameters, shared or one row per observation.
        y : Tensor or None
            Observed values or censoring endpoints; None uses the registered response.
        event : dict[str, object] or None
            Bound recording roles and sampling bounds; None requests ordinary response scoring.
        counted : torch.Tensor or None
            Whether each density counts; one that does not is zero and is not
            evaluated.

        Returns
        -------
        Tensor
            Recorded-event log likelihoods under the method's row and event reductions.
        """
        return self._call("log_prob_pointwise_event", x, y, event, counted=counted)

    def log_prob_pointwise_rows_event(self, x, y, event, *rows, counted=None):
        """Read selected event scores under parameter overrides.

        Parameters
        ----------
        x : Tensor
            Resolved response-family parameters, shared or one row per observation.
        y : Tensor or None
            Observed values or censoring endpoints; None uses the registered response.
        event : dict[str, object] or None
            Bound recording roles and sampling bounds; None requests ordinary response scoring.
        *rows : tuple[Tensor, ...]
            Selected plate indices, outermost observation axis first.
        counted : torch.Tensor or None
            Whether each density counts; one that does not is zero and is not
            evaluated.

        Returns
        -------
        Tensor
            Recorded-event log likelihoods under the method's row and event reductions.
        """
        return self._call(
            "log_prob_pointwise_rows_event", x, y, event, *rows, counted=counted
        )

    def log_prob_rows_event(self, x, y, event, *rows):
        """Sum selected event scores under parameter overrides.

        Parameters
        ----------
        x : Tensor
            Resolved response-family parameters, shared or one row per observation.
        y : Tensor or None
            Observed values or censoring endpoints; None uses the registered response.
        event : dict[str, object] or None
            Bound recording roles and sampling bounds; None requests ordinary response scoring.
        *rows : tuple[Tensor, ...]
            Selected plate indices, outermost observation axis first.

        Returns
        -------
        Tensor
            Recorded-event log likelihoods under the method's row and event reductions.
        """
        return self._call("log_prob_rows_event", x, y, event, *rows)

    def rsample_event(self, x, sample_shape, event):
        """Draw the truncated sampling law under parameter overrides.

        Parameters
        ----------
        x : Tensor
            Resolved response-family parameters, shared or one row per observation.
        sample_shape : torch.Size
            Leading independent sampling dimensions.
        event : dict[str, object] or None
            Bound recording roles and sampling bounds; None requests ordinary response scoring.

        Returns
        -------
        Tensor
            Response draws with retained sample, observation, array, and event axes.
        """
        return self._call("rsample_event", x, sample_shape, event)

    def sampling_distribution(self, x, event=None):
        """Construct the response law under parameter overrides.

        Parameters
        ----------
        x : Tensor
            Resolved response-family parameters, shared or one row per observation.
        event : dict[str, object] or None
            Bound recording roles and sampling bounds; None requests ordinary response scoring.

        Returns
        -------
        Distribution
            Underlying response sampling law, normalized on any truncation interval.
        """
        return self._call("sampling_distribution", x, event)

    def __getattr__(self, name: str) -> torch.Tensor | torch.nn.Module:
        """Read a submodule, or any other attribute from the inner morphism.

        Parameters
        ----------
        name : str
            The attribute.

        Returns
        -------
        torch.Tensor | torch.nn.Module
            The registered submodule or parameter of that name, else the
            inner morphism's attribute, so a strategy reading its
            parameter methods sees them.
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "_inner":
                raise
            return getattr(super().__getattr__("_inner"), name)


class _SubsampledMorphism(ContinuousMorphism):
    """A plated site's morphism scored at a subset of its plate rows, rescaled.

    Parameters
    ----------
    inner : ContinuousMorphism
        The site's morphism, run under any parameters a ``Param`` handler
        supplied; it scores a subset of rows through ``log_prob_rows``.
    rows : tuple[torch.Tensor, ...]
        One index per plate axis of the site, outermost first: the
        subset's rows along a subsampled axis, every row along another.
    factor : float
        The product, over the subsampled axes, of the axis's extent over
        the subset's size.
    """

    def __init__(
        self,
        inner: ContinuousMorphism,
        rows: tuple[torch.Tensor, ...],
        factor: float,
    ) -> None:
        super().__init__(inner.domain, inner.codomain)
        self._inner = inner
        self._rows = rows
        self._factor = factor

    def rsample(  # type: ignore[override]
        self, x: torch.Tensor, sample_shape: torch.Size = torch.Size()
    ) -> torch.Tensor:
        """Draw every row of the plate, as the inner morphism does.

        Parameters
        ----------
        x : torch.Tensor
            The input.
        sample_shape : torch.Size
            Extra sample dimensions.

        Returns
        -------
        torch.Tensor
            The draw.
        """
        return self._inner.rsample(x, sample_shape)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """The subset's log density times the plate's factor.

        Parameters
        ----------
        x : torch.Tensor
            The input.
        y : torch.Tensor
            The site's value.

        Returns
        -------
        torch.Tensor
            ``factor`` times the summed log density of the kept rows.
        """
        log_prob_rows = getattr(self._inner, "log_prob_rows")
        return self._factor * log_prob_rows(x, y, *self._rows)


def _subsampled_rows(
    run: RunContext,
    step: HostStep,
    spec: Draw | Observe,
    morphism: ContinuousMorphism,
) -> tuple[tuple[torch.Tensor, ...], float] | None:
    """The rows a site is scored at under the run's subsampled plates.

    Parameters
    ----------
    run : RunContext
        The run, with the subsets its handlers registered.
    step : HostStep
        The site's host step.
    spec : Draw | Observe
        The site's step record.
    morphism : ContinuousMorphism
        The site's declared morphism.

    Returns
    -------
    tuple[tuple[torch.Tensor, ...], float] | None
        One index per plate axis of the site and the site's factor, or
        ``None`` for a site in no subsampled plate.

    Raises
    ------
    ValueError
        If the site is in a subsampled plate but its morphism has no
        per-row density, or the plate's extent at the site is not fixed.
    """
    if not run.subsamples:
        return None
    label = step.site
    assert label is not None
    found = subsampled_rows(label, site_plates(step.program, spec), run.subsamples)
    if found is not None and not isinstance(morphism, PlateDraw | VectorisedObserve):
        raise ValueError(
            f"site {label!r} ranges over a subsampled plate, but it draws from "
            f"{type(morphism).__name__}, which has no density per plate row; "
            "only a plate draw or a plated observation can be subsampled"
        )
    return found


def _refuse_split_rows(
    step: HostStep, spec: Observe, law: ResponseLaw, conditions: RunConditions
) -> None:
    """Refuse a subset of the entries each row of a response holds.

    Parameters
    ----------
    step : HostStep
        The response's host step.
    spec : Observe
        Its step record.
    law : ResponseLaw
        Its law, which names the plate of its rows.
    conditions : RunConditions
        The run's conditions.

    Raises
    ------
    ValueError
        If a subsampled plate of the response is not the plate of its rows.
    """
    for name, _ in site_plates(step.program, spec):
        if name in conditions.subsets and name != law.row_axis:
            raise ValueError(
                f"the subset of plate {name!r} keeps some entries of each row of "
                f"{step.site!r}; a row's entries are one term of the block's "
                "class weights, so a part of them does not estimate it. "
                "Subsample whole units"
            )


def _split_observations[V: GivenValue](
    program: MonadicProgram, observations: Mapping[str, V]
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, V]]:
    """Split observations into site values and host data.

    A site a scan reaches once per position is one stacked site: its
    value, under ``"<label>"``, lays its occurrences out on the axis after
    the batch, ``(batch, seq_len, ...)``, entry ``[:, n]`` being the
    ``n``-th occurrence in the order the scan visits the positions (for
    a reversed scan, which visits the last position first, entry
    ``[:, 0]`` is the value at the last position).

    Parameters
    ----------
    program : MonadicProgram
        The program.
    observations : Mapping[str, V]
        Values keyed by name: tensors, or host data of any form.

    Returns
    -------
    tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, V]]
        The values at declared sites, keyed by site address; the values
        standing in for let bindings, by name, which their steps read
        rather than compute; and the remaining entries, which are host
        data the program's steps read by name. An observed input also
        appears as host data when a step reads it before it is observed.

    Raises
    ------
    HostValueError
        If the observations are not a mapping keyed by names.
    ValueError
        If an observation names one variable of a destructuring draw or
        one occurrence of a scanned site, lays a scanned site's values out
        with no position axis, or names a binding a scan or a call
        computes.
    """
    declared: dict[str, str] = {}
    computed: set[str] = set()
    for spec in program.steps:
        if isinstance(spec, Let | Score):
            computed.add(spec.name)
    for label in once_sites(program):
        for name in label.split(","):
            declared[name] = label
    scanned = scanned_sites(program)
    derived, _ = derived_bindings(program)
    sites: dict[str, torch.Tensor] = {}
    supplied: dict[str, torch.Tensor] = {}
    data: dict[str, V] = {}
    for name, value in host_observations(observations).items():
        base, at, occurrence = name.rpartition("@")
        if name in computed:
            supplied[name] = _given_tensor(name, value, "a let binding")
        elif name in scanned:
            value = _given_tensor(name, value, "a site")
            if value.dim() < 2:
                raise ValueError(
                    f"observation {name!r} is a site reached once per scan "
                    f"position, so its values are laid out (batch, seq_len, "
                    f"...); got shape {tuple(value.shape)}"
                )
            sites[name] = value
        elif at and occurrence.isdigit() and base in scanned:
            raise ValueError(
                f"{name!r} names one occurrence of {base!r}, a site reached once "
                f"per scan position, which is one stacked site: give every "
                f"occurrence at once under {base!r}, laid out (batch, seq_len, ...)"
            )
        elif name in derived:
            raise ValueError(
                f"{name!r} is computed by a scan or a call from the sites it "
                f"reaches, so it cannot be supplied; supply those sites instead"
            )
        else:
            label = declared.get(name)
            if label is None:
                data[name] = value
            elif label == name:
                sites[name] = _given_tensor(name, value, "a site")
                if name in program._observed_host_inputs:
                    data[name] = value
            else:
                raise ValueError(
                    f"observation {name!r} names one variable of the destructuring "
                    f"draw {label!r}; observe the draw as a whole"
                )
    return sites, supplied, data


def _given_tensor(name: str, value: GivenValue, role: str) -> torch.Tensor:
    """Narrow a value given at a site or for a let binding to its tensor.

    The reference machine lays every site value and let value out on the
    run axis, so each is a tensor; only host data may be structured.

    Parameters
    ----------
    name : str
        The name the value is given under.
    value : GivenValue
        The value given.
    role : str
        What the name is, for the message.

    Returns
    -------
    torch.Tensor
        The value.

    Raises
    ------
    TypeError
        If the value is not a tensor.
    """
    if isinstance(value, torch.Tensor):
        return value
    raise TypeError(
        f"{name!r} is {role} of the program, whose value is a tensor laid out "
        f"on the run axis; got {type(value).__name__}"
    )


def _host(argument: object) -> HostValue:
    """Narrow the argument a host function receives to a host value.

    Parameters
    ----------
    argument : object
        The argument the ``Compute`` handler passed.

    Returns
    -------
    HostValue
        The same argument.

    Raises
    ------
    TypeError
        If the argument is not a host value.
    """
    if not host_value(argument):
        raise TypeError(
            f"a host step received a {type(argument).__name__}, not a host value"
        )
    return argument


def _environment(step: HostStep, argument: object) -> dict[str, torch.Tensor]:
    """Rebuild the host environment a step reads from its argument tuple.

    Parameters
    ----------
    step : HostStep
        The step, naming the locals in order.
    argument : object
        The environment tuple the request carried.

    Returns
    -------
    dict[str, torch.Tensor]
        The locals by name.

    Raises
    ------
    TypeError
        If the argument is not a tuple of the step's arity.
    """
    if not isinstance(argument, tuple) or len(argument) != len(step.environment):
        raise TypeError(
            f"host step expects an environment of {len(step.environment)} values"
        )
    return dict(zip(step.environment, argument, strict=True))


def _check_sequence_layouts(
    kernel: ProgramKernel, observations: Mapping[str, torch.Tensor]
) -> None:
    """Check every whole-sequence value of a scanned site against its site.

    Parameters
    ----------
    kernel : ProgramKernel
        The program's encoding.
    observations : Mapping[str, torch.Tensor]
        The values given, by name.

    Raises
    ------
    ValueError
        If a value given under a scanned site's label is not laid out
        ``(batch, seq_len, *event)`` for the site's event shape, as a
        single position's value or a final state would not be.
    """
    for label, value in observations.items():
        if label not in kernel.scanned:
            continue
        event = kernel.site_events[label]
        prefix = kernel.scan_depths[label] + 1
        if value.dim() != prefix + len(event) or any(
            size is not None and size != actual
            for size, actual in zip(event, value.shape[prefix:], strict=True)
        ):
            positions = ", seq_len" * kernel.scan_depths[label]
            layout = positions + "".join(
                f", {size if size is not None else 'event'}" for size in event
            )
            raise ValueError(
                f"{label!r} names a site reached once per scan position, so a "
                f"value under that name is the sequence of every position's "
                f"value, laid out (batch{layout}); got shape "
                f"{tuple(value.shape)}"
            )


def _observations_in_visit_order(
    kernel: ProgramKernel, sites: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Arrange a run's scan observations in the order its handler reads them.

    Parameters
    ----------
    kernel : ProgramKernel
        Encoding with the direction of each enclosing scan.
    sites : dict[str, torch.Tensor]
        Site values. Observations have their occurrences in input order.

    Returns
    -------
    dict[str, torch.Tensor]
        Site values in visit order. Latent trajectories are already in
        visit order and retain their entries.
    """
    for label, axes in kernel.reversed_observation_axes.items():
        if label in sites:
            sites[label] = sites[label].flip(axes)
    return sites


def _site_morphism(kernel: ProgramKernel, address: str) -> ContinuousMorphism | None:
    """The morphism a site address draws from.

    Parameters
    ----------
    kernel : ProgramKernel
        The program's encoding.
    address : str
        A site's label; a site a scan reaches once per position is one
        stacked site under its label.

    Returns
    -------
    ContinuousMorphism | None
        The morphism, or ``None`` for a label no sample request uses.
    """
    return kernel.site_morphisms.get(address)


def _canonical(
    morphism: ContinuousMorphism | None, value: torch.Tensor
) -> torch.Tensor:
    """Restore a clamped plate latent's structured shape.

    Parameters
    ----------
    morphism : ContinuousMorphism | None
        The site's morphism, or ``None`` when no sample request uses
        the site.
    value : torch.Tensor
        The clamped value, which may arrive flattened.

    Returns
    -------
    torch.Tensor
        The value in the shape the morphism scores, when it has a
        canonical latent shape; the value unchanged otherwise.
    """
    canonical = getattr(morphism, "canonical_latent", None)
    if canonical is not None:
        return canonical(value)
    return value


def _sequence(step: Scan, value: torch.Tensor) -> torch.Tensor:
    """A scan's sequence with its positions on the axis after the batch.

    Parameters
    ----------
    step : Scan
        The scan.
    value : torch.Tensor
        The sequence as bound: ``(batch, seq_len)`` for a discrete
        entry, else ``(batch, seq_len, dim)`` or the folded
        ``(batch, seq_len * dim)``.

    Returns
    -------
    torch.Tensor
        ``(batch, seq_len)`` for a discrete entry, else
        ``(batch, seq_len, dim)``.

    Raises
    ------
    ValueError
        If the value has no position axis the step's entry width reads.
    """
    body = step.step
    assert isinstance(body, MonadicProgram)
    assert body._param_dims is not None and body._param_is_continuous is not None
    width = body._param_dims[0]
    if not body._param_is_continuous[0]:
        if value.dim() == 3 and int(value.shape[-1]) == 1:
            value = value.squeeze(-1)
        if value.dim() != 2:
            raise ValueError(
                f"scan {step.name!r}: a sequence of discrete entries is laid "
                f"out (batch, seq_len); got shape {tuple(value.shape)}"
            )
        return value
    if value.dim() == 3 and int(value.shape[-1]) == width:
        return value
    if value.dim() == 2 and int(value.shape[-1]) % width == 0:
        return value.reshape(value.shape[0], -1, width)
    raise ValueError(
        f"scan {step.name!r}: a sequence of {width}-wide entries is laid out "
        f"(batch, seq_len, {width}) or (batch, seq_len * {width}); got shape "
        f"{tuple(value.shape)}"
    )


def _plated(morphism: torch.nn.Module | None) -> bool:
    """Whether a site's morphism draws a plate's rows rather than one value.

    A plated site's value in one run is laid out along its plate's rows,
    with no leading run axis; every other site's value in one run leads
    with a run axis of length one.

    Parameters
    ----------
    morphism : torch.nn.Module | None
        The site's morphism, or ``None`` for a label no draw uses.

    Returns
    -------
    bool
        ``True`` for a `PlateDraw`, a `VectorisedObserve`, or the
        observation a ``marginalize`` block integrates over its plate,
        a `MarginalizedFactor`.
    """
    return isinstance(morphism, PlateDraw | VectorisedObserve | MarginalizedFactor)


def _event_numel(morphism: torch.nn.Module | None) -> int | None:
    """The number of elements a site that is not plated draws in one run.

    Parameters
    ----------
    morphism : torch.nn.Module | None
        The site's morphism, or ``None`` for a label no draw uses.

    Returns
    -------
    int | None
        The number of coordinates in a continuous codomain's carrier,
        one for a discrete codomain, or ``None`` when the site has no
        morphism. Matrix carriers use their full shape rather than their
        matrix dimension.
    """
    if morphism is None:
        return None
    codomain = getattr(morphism, "codomain", None)
    if isinstance(codomain, ContinuousSpace):
        return math.prod(getattr(codomain, "shape", codomain.event_shape))
    return 1


def _declared_event(morphism: torch.nn.Module | None, value: torch.Tensor) -> bool:
    """Check an exact intrinsic event shape before classifying a run axis.

    Parameters
    ----------
    morphism : torch.nn.Module or None
        Native law with optional explicit tensor-event geometry.
    value : torch.Tensor
        Supplied value before any run slicing.

    Returns
    -------
    bool
        True when all value axes belong to the explicitly declared event.
    """
    codomain = getattr(morphism, "codomain", None)
    return (
        isinstance(codomain, ContinuousSpace)
        and getattr(codomain, "intrinsic_shape", None) is not None
        and tuple(value.shape) == codomain.event_shape
    )


def _plated_value(
    morphism: PlateDraw | VectorisedObserve, value: torch.Tensor
) -> torch.Tensor:
    """Lay one run's value of a plated site out along its plate's rows.

    Parameters
    ----------
    morphism : PlateDraw | VectorisedObserve
        The site's morphism.
    value : torch.Tensor
        One run's value, holding the plate's elements in any layout,
        such as one with a leading axis of length one.

    Returns
    -------
    torch.Tensor
        The value at the observation's response layout, or at the
        plate draw's latent layout.
    """
    if isinstance(morphism, VectorisedObserve):
        return value.reshape(morphism.response.shape)
    return morphism.canonical_latent(value)


def _plated_numel(morphism: PlateDraw | VectorisedObserve) -> int:
    """The number of elements a plated site's value holds in one run.

    Parameters
    ----------
    morphism : PlateDraw | VectorisedObserve
        The site's morphism.

    Returns
    -------
    int
        The plate's rows times each row's width.
    """
    if isinstance(morphism, VectorisedObserve):
        return int(morphism.response.numel())
    return int(getattr(morphism.codomain, "dim"))


class _RunAxis:
    """Which bindings of one run carry the leading run axis.

    Within one run, a value read from the program's input, from a site
    that is not plated, or from a let or score computed from such a
    value leads with a run axis of length one; a plated site's value,
    host data every run shares, and a let computed only from those do
    not. Draws, the input, and the parameters of called and scanned
    programs are classified from the program's structure; a let's or a
    score's flag is recorded when the run computes it.

    Parameters
    ----------
    program : MonadicProgram
        The program the run executes.
    per_run_data : Mapping[str, bool]
        For each host datum the run reads, whether it was given one
        value per run (and so carries the run axis).
    """

    def __init__(
        self, program: MonadicProgram, per_run_data: Mapping[str, bool]
    ) -> None:
        self._flags: dict[tuple[int, str], bool] = {}
        self._aliases: dict[tuple[int, str], tuple[int, str]] = {}
        self._parents: dict[int, int] = {}
        self._sites: dict[str, bool] = {}
        top = id(program)
        self._flags[(top, INPUT_NAME)] = True
        for name, per_run in per_run_data.items():
            self._flags[(top, name)] = per_run
        self._index(program, entry=True)

    def _index(self, program: MonadicProgram, *, entry: bool) -> None:
        """Classify a program's parameters and draws, and its callees'.

        Parameters
        ----------
        program : MonadicProgram
            The program.
        entry : bool
            Whether the program is the one the run executes, whose
            parameters split the run's input.
        """
        key = id(program)
        if entry and program._params is not None:
            for name in program._params:
                self._flags[(key, name)] = True
        for spec in program.steps:
            if isinstance(spec, Draw | Observe):
                morphism = program.step_module(spec)
                flag = not _plated(morphism)
                for name in (*spec.names, ",".join(spec.names)):
                    self._flags[(key, name)] = flag
                self._sites[",".join(spec.names)] = flag
            elif isinstance(spec, CallStep):
                callee = spec.program
                assert isinstance(callee, MonadicProgram)
                parameters = (
                    callee._params if callee._params is not None else (INPUT_NAME,)
                )
                for parameter, argument in zip(parameters, spec.args, strict=True):
                    self._aliases[(id(callee), parameter)] = (key, argument)
                self._flags[(id(callee), INPUT_NAME)] = True
                self._parents[id(callee)] = key
                self._aliases[(key, spec.name)] = (
                    id(callee),
                    callee._return_vars[0],
                )
                self._index(callee, entry=False)
            elif isinstance(spec, Scan):
                body = spec.step
                assert isinstance(body, MonadicProgram)
                self._flags[(key, spec.name)] = True
                self._parents[id(body)] = key
                self._flags[(id(body), INPUT_NAME)] = True
                for name in body._params or ():
                    self._flags[(id(body), name)] = True
                # The step reads each input label as the binding the
                # scan names for it.
                for label, name in spec.bindings.items():
                    self._aliases[(id(body), label)] = (key, name)
                self._index(body, entry=False)

    def copy(self) -> _RunAxis:
        """An independent copy, as a fresh classification of the same run.

        A run records the flags of the bindings it computes; the copy
        starts from this classification's flags and records into its own.

        Returns
        -------
        _RunAxis
            The copy.
        """
        duplicate = _RunAxis.__new__(_RunAxis)
        duplicate._flags = dict(self._flags)
        duplicate._aliases = self._aliases
        duplicate._parents = self._parents
        duplicate._sites = dict(self._sites)
        return duplicate

    def given(self, program: MonadicProgram, label: str, flag: bool) -> None:
        """Record whether a site's given value carries the run axis.

        A value given for a site decides the flag by its own layout: an
        observation laid out along a plate's rows carries no run axis
        whatever morphism scores it.

        Parameters
        ----------
        program : MonadicProgram
            The program the run executes, whose site it is.
        label : str
            The site's label.
        flag : bool
            Whether the run's value leads with the run axis.
        """
        self._sites[label] = flag
        names = label.split(",")
        for name in (*names, label):
            self._flags[(id(program), name)] = flag

    def site(self, label: str) -> bool:
        """Whether a site's value in one run carries the run axis.

        Parameters
        ----------
        label : str
            The site's label, or ``"<label>@<n>"`` for an occurrence of
            a site a scan reaches once per position.

        Returns
        -------
        bool
            The site's flag; ``True`` for a site no step names.
        """
        base, at, occurrence = label.rpartition("@")
        key = base if at and occurrence.isdigit() else label
        return self._sites.get(key, True)

    def record(self, program: MonadicProgram, name: str, flag: bool) -> None:
        """Record whether a computed binding carries the run axis.

        Parameters
        ----------
        program : MonadicProgram
            The program the binding belongs to.
        name : str
            The binding.
        flag : bool
            Whether it carries the run axis.
        """
        self._flags[(id(program), name)] = flag

    def carries(self, program: MonadicProgram, name: str) -> bool:
        """Whether a binding of a program carries the run axis.

        Parameters
        ----------
        program : MonadicProgram
            The program the binding belongs to.
        name : str
            The binding.

        Returns
        -------
        bool
            Its flag.

        Raises
        ------
        RuntimeError
            If the binding is neither classified nor computed yet.
        """
        key = (id(program), name)
        seen: set[tuple[int, str]] = set()
        while key not in self._flags:
            if key in seen:
                raise RuntimeError(
                    f"the run cannot tell whether {name!r} carries the run axis"
                )
            seen.add(key)
            if key in self._aliases:
                key = self._aliases[key]
            elif key[0] in self._parents:
                # A called or scanned program reads the bindings of the
                # program it runs in that it does not bind itself.
                key = (self._parents[key[0]], key[1])
            else:
                raise RuntimeError(
                    f"the run cannot tell whether {name!r} carries the run axis"
                )
        return self._flags[key]


def _with_run_axis(value: RunValue) -> RunValue:
    """Give a value computed for one run its leading run axis back.

    Parameters
    ----------
    value : RunValue
        A tensor or a tuple of tensors computed from one run's values.

    Returns
    -------
    RunValue
        The value with a leading axis of length one on every tensor.

    Raises
    ------
    TypeError
        If the value is neither a tensor nor a tuple of tensors.
    """
    if isinstance(value, torch.Tensor):
        return value.unsqueeze(0)
    if isinstance(value, tuple):
        return tuple(_with_run_axis(item) for item in value)
    raise TypeError(
        f"a binding computed from per-run values is a {type(value).__name__}, "
        "not a tensor or a tuple of tensors"
    )


def _without_run_axis(name: str, value: RunValue) -> RunValue:
    """Drop the leading run axis `_with_run_axis` gave a value.

    Parameters
    ----------
    name : str
        The binding holding the value, for the error.
    value : RunValue
        A tensor, or a tuple of tensors, each leading with the run axis.

    Returns
    -------
    RunValue
        The value with that axis removed from every tensor.

    Raises
    ------
    RuntimeError
        If a tensor does not lead with an axis of length one.
    """
    if isinstance(value, tuple):
        return tuple(_without_run_axis(name, item) for item in value)
    if value.dim() == 0 or int(value.shape[0]) != 1:
        raise RuntimeError(
            f"binding {name!r} carries the run axis but has shape {tuple(value.shape)}"
        )
    return value.squeeze(0) if type(value) is torch.Tensor else value[0]


class _HostSteps:
    """The host functions serving one program's ``Compute`` instances.

    Parameters
    ----------
    run : RunContext
        The run.
    x : torch.Tensor
        The program input.
    axis : _RunAxis
        The classification of the run's bindings.
    """

    def __init__(self, run: RunContext, x: torch.Tensor, axis: _RunAxis) -> None:
        self.run = run
        self.program = run.kernel.program
        self.x = x
        self.axis = axis
        assert run.literal_dtype is not None
        self.literal_dtype = run.literal_dtype
        self._given_observations = frozenset(run.observations)

    def _one_run(
        self, step: HostStep, env: dict[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], bool]:
        """Drop the run axis from the values of an environment that carry it.

        A let or score step is a function of one run's values: the run
        axis is removed before it runs and restored on its result, so a
        reduction, an index, or a collection it builds reads the
        binding's own axes and never the run's.

        Parameters
        ----------
        step : HostStep
            The step, whose program names the bindings.
        env : dict[str, torch.Tensor]
            The bindings the step reads.

        Returns
        -------
        tuple[dict[str, torch.Tensor], bool]
            The bindings at one run's shape, and whether any of them
            carried the run axis.

        Raises
        ------
        RuntimeError
            If a binding classified as carrying the run axis does not
            lead with an axis of length one.
        """
        stripped: dict[str, torch.Tensor] = {}
        carried = False
        for name, value in env.items():
            if isinstance(value, torch.Tensor | tuple) and self.axis.carries(
                step.program, name
            ):
                stripped[name] = cast(torch.Tensor, _without_run_axis(name, value))
                carried = True
            else:
                stripped[name] = value
        return stripped, carried

    def serving(
        self, group: Mapping[str, HostStep]
    ) -> Callable[[object, ClauseContext], object]:
        """The host function of the steps that share one instance.

        Parameters
        ----------
        group : Mapping[str, HostStep]
            The steps, by the static site of their request.

        Returns
        -------
        Callable[[object, ClauseContext], object]
            The function of the step whose request is answered.
        """
        functions = {address: self.function(step) for address, step in group.items()}

        def serve(argument: object, context: ClauseContext) -> object:
            """Answer the request of one of the steps.

            Parameters
            ----------
            argument : object
                The environment tuple of the step.
            context : ClauseContext
                The services of the clause, which name the request.

            Returns
            -------
            object
                The step's result.
            """
            assert context.request is not None, "a clause answers a request"
            return functions[context.request.address[0]](argument, context)

        return serve

    def function(self, step: HostStep) -> Callable[[object, ClauseContext], object]:
        """The host function of a step.

        A draw reads its morphism's parameters by performing ``param``
        requests through the clause context; every other kind is a
        function of the environment tuple alone, `pure`.

        Parameters
        ----------
        step : HostStep
            The step.

        Returns
        -------
        Callable[[object, ClauseContext], object]
            The function the step's ``Compute`` handler calls with the
            environment tuple and the clause context.

        Raises
        ------
        ValueError
            If the step is of an unknown kind.
        """
        if step.kind == "draw":
            return lambda argument, context: self.draw(
                step,
                argument,
                lambda site, morphism: self._parameters(site, morphism, context),
                () if context.request is None else context.request.iterations,
            )
        pure = self.pure(step)
        return lambda argument, _context: pure(argument)

    def pure(self, step: HostStep) -> Callable[[object], object]:
        """The host function of a step that performs no effect.

        Parameters
        ----------
        step : HostStep
            The step, of any kind but ``"draw"``.

        Returns
        -------
        Callable[[object], object]
            The function of the environment tuple.

        Raises
        ------
        ValueError
            If the step is a draw, whose parameters are read through
            effects, or of an unknown kind.
        """
        if step.kind == "input":
            return self._split_input
        if step.kind == "draw":
            raise ValueError(
                "a draw step reads its parameters through effects; serve it with `draw`"
            )
        if step.kind == "apply":
            return lambda argument: self._apply(step, argument)
        if step.kind == "bind":
            return lambda argument: self._bind(step, argument)
        if step.kind == "let":
            return lambda argument: self._let(step, argument)
        if step.kind == "score":
            return lambda argument: self._score(step, argument)
        if step.kind == "pack":
            return lambda argument: self._pack(step, _host(argument))
        if step.kind == "scan_length":
            return lambda argument: self._scan_length(step, _host(argument))
        if step.kind == "scan_initial":
            return lambda argument: self._scan_initial(step, _host(argument))
        if step.kind == "scan_entry":
            return lambda argument: self._scan_entry(step, _host(argument))
        if step.kind == "scan_state":
            return lambda argument: self._scan_state(step, _host(argument))
        if step.kind == "scan_states":
            return lambda argument: self._scan_states(step, _host(argument))
        if step.kind == "scan_collect":
            return lambda argument: self._scan_collect(step, _host(argument))
        raise ValueError(f"unknown host step kind {step.kind!r}")

    def _split_input(self, argument: object) -> object:
        """Split the program input into its named parameters.

        Parameters
        ----------
        argument : object
            The environment tuple, holding the input first.

        Returns
        -------
        object
            The parameters as a tuple, an index squeezed to a vector.
        """
        program = self.program
        assert program._params is not None
        assert program._param_is_continuous is not None
        splits = split_components(
            self.x,
            program.domain,
            program._params,
            input_owner(program),
            partial(input_refusal, program),
        )
        del argument
        return tuple(
            part.squeeze(-1)
            if not continuous and part.dim() > 1 and part.shape[-1] == 1
            else part
            for part, continuous in zip(
                splits, program._param_is_continuous, strict=True
            )
        )

    def _input(
        self, spec: Draw | Observe, env: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """The input a draw step's morphism reads.

        Parameters
        ----------
        spec : Draw | Observe
            The step.
        env : dict[str, torch.Tensor]
            The bindings the step reads; the program's input among them
            when the step takes no arguments.

        Returns
        -------
        torch.Tensor
            The input of the program the step belongs to when the step
            takes no arguments; the run's input otherwise, which the
            arguments replace.
        """
        return env[INPUT_NAME] if spec.args is None else self.x

    def draw(
        self,
        step: HostStep,
        argument: object,
        parameters: Callable[[str, ContinuousMorphism], dict[str, torch.Tensor]],
        iterations: tuple[tuple[int, int], ...] = (),
    ) -> object:
        """Build the sampleable of a draw step.

        Parameters
        ----------
        step : HostStep
            The step.
        argument : object
            The environment tuple.
        parameters : Callable[[str, ContinuousMorphism], dict[str, torch.Tensor]]
            Reads the parameters of the morphism drawing at a site, by
            the morphism's own names: on the reference machine, through
            the ``param`` instance.
        iterations : tuple[tuple[int, int], ...]
            The loops the step runs in, as the request serving it carries
            them, which place an observation bound by an earlier step of
            a scan's step program among the site's occurrences.

        Returns
        -------
        object
            The morphism at its resolved input, under the parameters the
            ``param`` handlers answered.
        """
        spec = step.spec
        assert isinstance(spec, Draw | Observe)
        env = _environment(step, argument)
        morphism = step.program.step_module(spec)
        assert isinstance(morphism, ContinuousMorphism)
        resolved = step.program._input_parts(
            spec,
            self._input(spec, env),
            env,
            lambda name: self.axis.carries(step.program, name),
        )
        parts = None if isinstance(resolved, torch.Tensor) else resolved
        inp = resolved if parts is None else stack_parameters(*parts)
        assert step.site is not None
        if isinstance(spec, Observe) and len(spec.names) == 1 and spec.names[0] in env:
            address: str | tuple[str, tuple[int, ...]] = step.site
            if iterations:
                index = self.run.occurrences.at(step.site, iterations, "observation")
                assert isinstance(index, tuple)
                address = (step.site, index)
            if step.site not in self._given_observations:
                value = env[spec.names[0]]
                carries = self.axis.carries(step.program, spec.names[0])
                if _plated(morphism) and carries:
                    value = value[0]
                    carries = False
                self.run.observations[address] = _canonical(morphism, value)
                self.axis.given(step.program, step.site, carries)
        values = parameters(step.site, morphism)
        drawing: ContinuousMorphism = (
            _ParameterizedMorphism(morphism, values) if values else morphism
        )
        if isinstance(spec, Observe) and spec.law is not None:
            assert isinstance(morphism, MarginalizedFactor)
            stripped, _ = self._one_run(step, env)
            law = spec.law
            conditions = self._conditions(step)
            if not conditions.unconditioned and law.under is not None:
                law = law.under(conditions)
            _refuse_split_rows(step, spec, law, conditions)
            drawing = MarginalizedResponse(morphism, law, stripped)
        elif isinstance(spec, Observe) and spec.event is not None:
            from quivers.effects._observation_events import (
                RecordedObservation,
                resolve_event,
            )

            stripped, _ = self._one_run(step, env)
            payload = resolve_event(spec.event, stripped)
            drawing = RecordedObservation(drawing, morphism, payload)
        raw_morphism = drawing
        if isinstance(spec, Observe) and spec.weights is not None:
            from quivers.effects._observation_weights import WeightedObservation

            stripped, _ = self._one_run(step, env)
            weights = (
                _lookup_arg(stripped, spec.weights)
                if isinstance(spec.weights, str | Indexed)
                else spec.weights
            )
            drawing = WeightedObservation(drawing, morphism, weights, inp)
        # A response with a law of its own has its subsampled rows scored
        # by the step that holds its factor.
        subsampled = (
            None
            if isinstance(spec, Observe) and spec.law is not None
            else _subsampled_rows(self.run, step, spec, morphism)
        )
        if subsampled is not None:
            rows, factor = subsampled
            annotations = self.run.annotations.setdefault(step.site, {})
            annotations["subsample_scale"] = factor
            annotations["subsample_rows"] = rows
            drawing = _SubsampledMorphism(drawing, rows, factor)
        if isinstance(spec, Observe):
            from quivers.effects.observation_scoring import (
                observations_scored,
                _UnscoredObservation,
            )

            if not observations_scored(self.run):
                drawing = _UnscoredObservation(drawing)
        if drawing is morphism:
            return TorchSampleable(morphism=morphism, input=inp, parts=parts)
        return TorchSampleable(
            morphism=drawing,
            input=inp,
            declared=morphism,
            raw_morphism=raw_morphism,
            parts=parts,
        )

    def _parameters(
        self, site: str, morphism: ContinuousMorphism, context: ClauseContext
    ) -> dict[str, torch.Tensor]:
        """Read a morphism's parameters through the ``param`` instance.

        Parameters
        ----------
        site : str
            The site the morphism draws at, which qualifies the names.
        morphism : ContinuousMorphism
            The morphism.
        context : ClauseContext
            The clause context the requests are performed through.

        Returns
        -------
        dict[str, torch.Tensor]
            The parameter values, by the morphism's own names.
        """
        kernel = self.run.kernel
        values: dict[str, torch.Tensor] = {}
        for name, parameter in morphism.named_parameters():
            qualified = f"{site}.{name}"
            shape = tuple(int(extent) for extent in parameter.shape)
            type_ = tensor_type(
                REAL, tuple(IndexLiteral(value=extent, sort=NAT) for extent in shape)
            )
            request = EffectRequest(
                instance=kernel.param.entry.instance,
                effect=kernel.param.entry.effect,
                operation=PARAM_GET,
                static_arguments=(type_,),
                arguments=(LiteralValue(value=qualified, type=STRING),),
                result_type=type_,
                origin=SiteProvenance(
                    origin=SourceOrigin(
                        module=kernel.module.module,
                        structural_path=("sites", site, "parameters", name),
                        role="effect-request",
                        source_protocol=SOURCE_PROTOCOL,
                    )
                ),
            )
            value = context.evaluate(Perform(request=request))
            assert isinstance(value, torch.Tensor)
            values[name] = value
        return values

    def _apply(self, step: HostStep, argument: object) -> object:
        """Contract a categorical morphism's tensor against its input.

        Parameters
        ----------
        step : HostStep
            The step.
        argument : object
            The environment tuple.

        Returns
        -------
        object
            The morphism's action on the batched input.
        """
        spec = step.spec
        assert isinstance(spec, Draw | Observe)
        env = _environment(step, argument)
        module = step.program.step_module(spec)
        assert module is not None
        categorical = extract_morphism(module)
        assert categorical is not None
        inp = step.program._resolve_input(
            spec,
            self._input(spec, env),
            env,
            lambda name: self.axis.carries(step.program, name),
        )
        return step.program._apply_categorical_morphism(
            categorical, inp, self.x.shape[0]
        )

    def _bind(self, step: HostStep, argument: object) -> object:
        """Split a destructuring draw into its variables.

        Parameters
        ----------
        step : HostStep
            The step.
        argument : object
            The environment tuple, holding the joint draw last.

        Returns
        -------
        object
            One tensor per bound variable.
        """
        spec = step.spec
        assert isinstance(spec, Draw | Observe)
        env = _environment(step, argument)
        result = env[",".join(spec.names)]
        scratch: dict[str, torch.Tensor] = {}
        step.program._bind_result(spec, result, scratch)
        return tuple(scratch[name] for name in spec.names)

    def _let(self, step: HostStep, argument: object) -> object:
        """Compute a let binding.

        Parameters
        ----------
        step : HostStep
            The step.
        argument : object
            The environment tuple.

        Returns
        -------
        object
            The bound value: an alias, a closure's result, or a constant
            broadcast over the batch.
        """
        spec = step.spec
        assert isinstance(spec, Let)
        if step.program is self.program:
            supplied = self.run.supplied.get(spec.name)
            if supplied is not None:
                # A supplied value stands in for the computed one, so it
                # carries the run axis exactly when the computed value
                # would: when a binding the let reads carries it.
                _, carried = self._one_run(step, _environment(step, argument))
                if carried and (supplied.dim() == 0 or int(supplied.shape[0]) != 1):
                    supplied = supplied.unsqueeze(0)
                self.axis.record(step.program, spec.name, carried)
                return supplied
        env = _environment(step, argument)
        if isinstance(spec.value, str):
            self.axis.record(
                step.program, spec.name, self.axis.carries(step.program, spec.value)
            )
            return env[spec.value]
        if callable(spec.value):
            stripped, carried = self._one_run(step, env)
            conditions = None if spec.under is None else self._conditions(step)
            with literal_precision(self.literal_dtype):
                if (
                    spec.under is not None
                    and conditions is not None
                    and not conditions.unconditioned
                ):
                    value = spec.under(conditions)(stripped)
                elif spec.batched:
                    value = lift(spec.value, f"let step {spec.name!r}", stripped)
                else:
                    value = spec.value(stripped)
            if isinstance(value, ChartView | CorpusChart):
                # The checked program binds a deduction's answer, the
                # inside weight of its goal.
                value = value.goal_weight()
            if carried:
                value = _with_run_axis(value)
            self.axis.record(step.program, spec.name, carried)
            return value
        self.axis.record(step.program, spec.name, True)
        return torch.full(
            (self.x.shape[0],),
            spec.value,
            device=self.x.device,
            # An integral constant keeps the integer dtype its value infers.
            dtype=None if isinstance(spec.value, int) else self.literal_dtype,
        )

    def _score(self, step: HostStep, argument: object) -> object:
        """Compute a score step's contribution.

        Parameters
        ----------
        step : HostStep
            The step.
        argument : object
            The environment tuple.

        Returns
        -------
        object
            The contribution.
        """
        spec = step.spec
        assert isinstance(spec, Score)
        from quivers.effects.observation_scoring import observations_scored

        if spec.role == "likelihood" and not observations_scored(self.run):
            self.axis.record(step.program, spec.name, True)
            return torch.zeros(self.x.shape[0], device=self.x.device)
        stripped, carried = self._one_run(step, _environment(step, argument))
        conditions = None if spec.under is None else self._conditions(step)
        with literal_precision(self.literal_dtype):
            if (
                spec.under is not None
                and conditions is not None
                and not conditions.unconditioned
            ):
                value = spec.under(conditions)(stripped)
            elif spec.batched:
                value = lift(spec.score, f"score step {spec.name!r}", stripped)
            else:
                value = spec.score(stripped)
        if carried:
            value = _with_run_axis(value)
        self.axis.record(step.program, spec.name, carried)
        return value

    def _conditions(self, step: HostStep) -> RunConditions:
        """What the run does to the factors a step evaluates.

        Parameters
        ----------
        step : HostStep
            The step.

        Returns
        -------
        RunConditions
            The run's conditions at the step; a site a scan reaches once
            per position is one stacked site, fixed at every position or
            at none.
        """
        del step
        return self.run.conditions()

    def _pack(self, step: HostStep, argument: HostValue) -> torch.Tensor:
        """Assemble a called program's input from its parameters.

        Parameters
        ----------
        step : HostStep
            The step, of the called program.
        argument : HostValue
            The environment tuple, holding the parameters in order.

        Returns
        -------
        torch.Tensor
            The parameters stacked along the feature axis, the layout
            the program's input split reads.
        """
        env = _environment(step, argument)
        params = step.program._params
        assert params is not None
        return step.program._stack_tensors([env[name] for name in params])

    def _scan_length(self, step: HostStep, argument: HostValue) -> int:
        """The number of positions a scan runs over.

        Parameters
        ----------
        step : HostStep
            The step.
        argument : HostValue
            The environment tuple, holding the sequence.

        Returns
        -------
        int
            The sequence's length.
        """
        spec = step.spec
        assert isinstance(spec, Scan)
        (value,) = _environment(step, argument).values()
        return int(_sequence(spec, value).shape[1])

    def _scan_initial(self, step: HostStep, argument: HostValue) -> torch.Tensor:
        """A scan's initial state, one row per row of the sequence.

        Parameters
        ----------
        step : HostStep
            The step.
        argument : HostValue
            The environment tuple, holding the sequence and, for a scan
            that starts from a binding, that binding.

        Returns
        -------
        torch.Tensor
            The initial state, ``(batch, dim H)``: the binding the scan
            starts from, else the scan's own state when it has one, else
            zero.

        Raises
        ------
        ValueError
            If the binding the scan starts from does not hold one state
            per row.
        """
        spec = step.spec
        assert isinstance(spec, Scan)
        environment = _environment(step, argument)
        value = environment[step.environment[0]]
        batch = int(value.shape[0])
        body = spec.step
        width = int(getattr(body.codomain, "dim"))
        if spec.initial_from is not None:
            start = environment[spec.initial_from]
            if start.dim() == 2 and tuple(start.shape) == (batch, width):
                return start
            if start.dim() == 1 and int(start.shape[0]) == width:
                return start.unsqueeze(0).expand(batch, -1)
            if start.numel() == batch * width:
                return start.reshape(batch, width)
            raise ValueError(
                f"scan {spec.name!r} starts from {spec.initial_from!r}, of shape "
                f"{tuple(start.shape)}, which is not one state of width {width} "
                f"per row of the batch of {batch}"
            )
        if spec.initial is not None:
            return spec.initial.unsqueeze(0).expand(batch, -1)
        dtype = value.dtype if value.is_floating_point() else torch.get_default_dtype()
        return torch.zeros(batch, width, device=value.device, dtype=dtype)

    def _scan_state(self, step: HostStep, argument: HostValue) -> torch.Tensor:
        """The state a scan's step returned, carried to the next position.

        Parameters
        ----------
        step : HostStep
            The step.
        argument : HostValue
            The environment tuple, holding the returned state.

        Returns
        -------
        torch.Tensor
            The state, ``(batch, dim H)``.

        Raises
        ------
        ValueError
            If the step returned a value of another width.
        """
        spec = step.spec
        assert isinstance(spec, Scan)
        (value,) = _environment(step, argument).values()
        width = int(getattr(spec.step.codomain, "dim"))
        if value.dim() == 1 and width == 1:
            value = value.unsqueeze(-1)
        if value.dim() != 2 or int(value.shape[-1]) != width:
            raise ValueError(
                f"scan {spec.name!r}: the step returned a state of shape "
                f"{tuple(value.shape)}, not (batch, {width})"
            )
        return value

    def _scan_entry(self, step: HostStep, argument: HostValue) -> torch.Tensor:
        """The entry a scan reads at the next position it visits.

        Parameters
        ----------
        step : HostStep
            The step.
        argument : HostValue
            The environment tuple, holding the sequence and the count of
            positions visited.

        Returns
        -------
        torch.Tensor
            ``(batch,)`` for a discrete entry, else ``(batch, dim)``: the
            entry at the count's position, or, for a reversed scan, at
            the position that many from the end.
        """
        spec = step.spec
        assert isinstance(spec, Scan)
        env = _environment(step, argument)
        visited = host_index(env[SCAN_POSITION], "a scan's position")
        sequence = _sequence(spec, env[SCAN_SEQUENCE])
        position = int(sequence.shape[1]) - 1 - visited if spec.reverse else visited
        return sequence[:, position]

    def _scan_states(self, step: HostStep, argument: HostValue) -> torch.Tensor:
        """The states a scan returning every state has gathered at its start.

        Parameters
        ----------
        step : HostStep
            The step.
        argument : HostValue
            The environment tuple, holding the sequence.

        Returns
        -------
        torch.Tensor
            No states, ``(batch, 0, dim H)``, on the sequence's device.
        """
        spec = step.spec
        assert isinstance(spec, Scan)
        (value,) = _environment(step, argument).values()
        width = int(getattr(spec.step.codomain, "dim"))
        dtype = value.dtype if value.is_floating_point() else torch.get_default_dtype()
        return torch.zeros(
            int(value.shape[0]), 0, width, device=value.device, dtype=dtype
        )

    def _scan_collect(self, step: HostStep, argument: HostValue) -> torch.Tensor:
        """Gather the state a scan's step returned among the scan's states.

        Parameters
        ----------
        step : HostStep
            The step.
        argument : HostValue
            The environment tuple, holding the states gathered so far and
            the state the step returned.

        Returns
        -------
        torch.Tensor
            The states, ``(batch, visited, dim H)``, in input order: the
            new state after the others, or, for a reversed scan, which
            visits the positions from the last, before them.
        """
        spec = step.spec
        assert isinstance(spec, Scan)
        env = _environment(step, argument)
        gathered = env[SCAN_STATES]
        state = env["__scan_next"].unsqueeze(1).to(gathered.dtype)
        parts = (state, gathered) if spec.reverse else (gathered, state)
        return torch.cat(parts, dim=1)


#: The kernel encodings and validated run modules of each program, keyed
#: by the program. An encoding depends on the program's steps and the
#: data names a run supplies; a run module also depends on the handlers
#: the run installs, whose definitions the module's identity carries. A
#: run rebuilds neither, so a program traced many times pays for its
#: encoding and its module's validation once.
_KERNELS: weakref.WeakKeyDictionary[
    MonadicProgram, dict[tuple[str, ...], ProgramKernel]
] = weakref.WeakKeyDictionary()
_RUN_MODULES: weakref.WeakKeyDictionary[
    MonadicProgram,
    dict[
        tuple[tuple[str, ...], tuple[tuple[NamedEffectInstance, HandlerDef], ...]],
        tuple[QiecModule, KernelRegistry],
    ],
] = weakref.WeakKeyDictionary()


def _cached_kernel(program: MonadicProgram, data: tuple[str, ...]) -> ProgramKernel:
    """The kernel encoding of a program at the given data names.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    data : tuple[str, ...]
        The names of the host data a run supplies, sorted.

    Returns
    -------
    ProgramKernel
        The encoding, built once per program and data-name set.
    """
    kernels = _KERNELS.setdefault(program, {})
    kernel = kernels.get(data)
    if kernel is None:
        kernel = program_kernel(program, data)
        kernels[data] = kernel
    return kernel


def _checked_run_module(
    program: MonadicProgram, kernel: ProgramKernel, installations: list[Installation]
) -> tuple[QiecModule, KernelRegistry]:
    """Reuse the checked static wrapper while runtime installations stay fresh.

    Parameters
    ----------
    program : MonadicProgram
        The owning program; the cache retains it weakly.
    kernel : ProgramKernel
        Its encoding for this set of host data names.
    installations : list[Installation]
        Fresh runtime handlers, whose instance and complete declaration
        determine the static wrapper. Their executable closures are not cached.

    Returns
    -------
    tuple[QiecModule, KernelRegistry]
        The immutable run module and its validated registry.
    """
    modules = _RUN_MODULES.setdefault(program, {})
    key = (
        kernel.data,
        tuple((item.instance, item.runtime.definition) for item in installations),
    )
    cached = modules.get(key)
    if cached is not None:
        return cached
    result_type = kernel.result_type
    entry = kernel.module.computations[0]
    parameters = [Local(name=local.name, type=local.type) for local in entry.parameters]
    call = Call(
        callee=entry.id,
        name=entry.name,
        static_arguments=(),
        arguments=tuple(Var(local=parameter) for parameter in parameters),
        result_type=result_type,
        effects=entry.type.effects,
        origin=SourceOrigin(
            module=kernel.module.module,
            structural_path=("run", "call"),
            role="call",
            source_protocol=SOURCE_PROTOCOL,
        ),
    )
    body = handle_chain(installations, call)
    wrapper = NamedComputation(
        id=ComputationId.derive(kernel.module.module, "computation", RUN),
        name=RUN,
        telescope=(),
        parameters=tuple(parameters),
        body=body,
        type=ComputationType(effects=EffectRow(), result=result_type),
        origin=SourceOrigin(
            module=kernel.module.module,
            structural_path=("run",),
            role="computation",
            source_protocol=SOURCE_PROTOCOL,
        ),
    )
    module = QiecModule(
        module=kernel.module.module,
        source_protocol=kernel.module.source_protocol,
        effects=kernel.module.effects,
        instances=kernel.module.instances,
        handlers=tuple(
            installation.runtime.definition for installation in installations
        ),
        computations=(*kernel.module.computations, wrapper),
    )
    registry = validate_module(module)
    # Custom handler declarations can vary on every invocation. Bound the
    # per-program cache without retaining any observations or handler state.
    if len(modules) >= 64:
        modules.pop(next(iter(modules)))
    modules[key] = (module, registry)
    return module, registry


def _element_admits(element: TypeExpr, value: torch.Tensor) -> bool:
    """Whether a tensor's dtype holds values of a checked element type.

    Parameters
    ----------
    element : TypeExpr
        The checked element type: ``Real``, ``Int``, or ``Bool``.
    value : torch.Tensor
        The supplied tensor.

    Returns
    -------
    bool
        True when the dtype is floating for ``Real``, a non-boolean
        integer for ``Int``, and boolean for ``Bool``; True for any other
        element type, whose host representation the run does not fix.
    """
    if element == REAL:
        return value.is_floating_point()
    if element == INT:
        return (
            not value.is_floating_point()
            and not value.is_complex()
            and (value.dtype != torch.bool)
        )
    if element == BOOL:
        return value.dtype == torch.bool
    return True


def check_host_data(
    program: MonadicProgram | CheckedProgram,
    data: Mapping[str, GivenValue],
    runs: int | None = None,
) -> dict[str, bool]:
    """Refuse host data that does not inhabit the program's checked types.

    The checked elaboration types every free name a program reads, and
    every target the module renders to reads the name at that type. A
    datum whose shape or element type differs would make the run compute
    a model the checked module does not describe, so it is refused. A
    dimension the checked type leaves as an extent variable takes the
    length of the first datum it shapes, and every later datum it shapes
    must agree. A run over an input batch replicates the whole program
    once per batch entry, so a datum may also carry one leading axis of
    the batch's length, one value of its checked type per run. A datum
    that fills a parameter of a plated draw directly, listed in the
    program's ``host_data_shared``, may also omit the plate axis its
    checked type leads with: it is then one value every row shares.

    Parameters
    ----------
    program : MonadicProgram or CheckedProgram
        The program, whose ``host_data_types`` give the checked types.
    data : Mapping[str, GivenValue]
        The supplied host data, by name.
    runs : int | None
        The length of the input batch, whose axis a datum may lead with;
        ``None`` admits no such axis.

    Returns
    -------
    dict[str, bool]
        For each checked datum supplied, whether it leads with the input
        batch's axis, one value per run, rather than one value every run
        shares.

    Raises
    ------
    ValueError
        If a datum's shape differs from the shape its checked type names,
        or an extent variable is fixed at two different lengths.
    TypeError
        If a datum's element type is not the one its checked type names.
    ExecutionFailure
        With code ``qiec-run-argument``, at the program, naming the
        parameter and its type, if a datum of records, variants, products,
        families or sums does not inhabit its checked type
        (`host_argument`).
    """
    return _checked_host_data(program, data, runs)[0]


def checked_value_ranges(
    program: MonadicProgram, data: Mapping[str, GivenValue], runs: int | None
) -> tuple[dict[str, bool], ValueRanges]:
    """Check host data, and give the ranges other values of their layout pass in.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    data : Mapping[str, GivenValue]
        The supplied host data, by name.
    runs : int | None
        The length of the input batch; ``None`` admits no run axis.

    Returns
    -------
    tuple[dict[str, bool], ValueRanges]
        Whether each checked datum is given one value per run, as
        `check_host_data` returns it, and the ranges of the integers.

    Raises
    ------
    ValueError, TypeError, ExecutionFailure
        If `check_host_data` refuses a datum.
    """
    per_run, sizes = _checked_host_data(program, data, runs)
    return per_run, ValueRanges(program, data, sizes)


def _checked_host_data(
    program: MonadicProgram | CheckedProgram,
    data: Mapping[str, GivenValue],
    runs: int | None,
) -> tuple[dict[str, bool], dict[str, int]]:
    """Check host data as `check_host_data` does, with the extents that hold them.

    Parameters
    ----------
    program : MonadicProgram or CheckedProgram
        The program.
    data : Mapping[str, GivenValue]
        The supplied host data, by name.
    runs : int | None
        The length of the input batch; ``None`` admits no run axis.

    Returns
    -------
    tuple[dict[str, bool], dict[str, int]]
        Whether each checked datum is given one value per run, and, for
        each datum of ``Fin n`` or with an index bound, the least extent
        its values are below.

    Raises
    ------
    ValueError, TypeError, ExecutionFailure
        If a datum is refused.
    """
    from quivers.qiec.numbers import number_kind
    from quivers.qiec.types import IndexSum
    from quivers.qiec.index_arithmetic import infer_index_extents

    extents: dict[str, tuple[int, str]] = {}
    affine_equations: list[tuple[IndexTerm, int]] = []
    per_run_data: dict[str, bool] = {}
    sizes: dict[str, int] = {}
    axes: dict[str, tuple[TypeExpr, tuple[IndexTerm, ...]]] = {}
    nonnegative = (
        {
            parameter.name
            for parameter in program.input_contract.parameters
            if parameter.constraint == "nonnegative"
        }
        if program.input_contract is not None
        else set()
    )
    for name, expected in program.host_data_types.items():
        if name not in data:
            continue
        split = tensor_shape(expected)
        element, dimensions = (expected, ()) if split is None else split
        rendered = render_static(expected)
        layouts = [tuple(dimensions)]
        if name in program.host_data_shared and dimensions:
            layouts.append(tuple(dimensions[1:]))
        value = None
        if element == STRING:
            # Text has no tensor form: a sentence is a sequence of tokens,
            # a corpus a sequence of equally long sentences.
            supplied = _string_shape(name, data[name], rendered)
            per_run, layout = _matching_layout(supplied, layouts, runs)
        elif number_kind(element) is None:
            # records, variants, tuples, and families have no tensor form
            # either: the datum is nested sequences of their JSON forms, and
            # its shape and a read at its type decide its layout
            entry, registry = host_entry(program)
            nested = nested_arrays(data[name])
            given_per_run, layout = structured_layout(
                entry, registry, name, element, nested, layouts, runs
            )
            supplied = structured_shape(
                name, nested, len(layout) + given_per_run, rendered
            )
            per_run = supplied[1:] if given_per_run else supplied
        else:
            try:
                value = torch.as_tensor(data[name])
            except (TypeError, ValueError, RuntimeError) as error:
                raise TypeError(
                    f"host datum {name!r} cannot be read at checked type {rendered}"
                ) from error
            supplied = tuple(value.shape)
            per_run, layout = _matching_layout(supplied, layouts, runs)
        if layout is None:
            admissible = " or ".join(rendered_shape(item) for item in layouts)
            shared = (
                ", the second a value every row of the plate shares"
                if len(layouts) > 1
                else ""
            )
            note = program.host_data_notes.get(name)
            raise ValueError(
                f"host datum {name!r} has shape {supplied}, but the checked "
                f"program reads it at type {rendered}, of shape "
                f"{admissible}{shared}; supply data of that shape"
                + ("" if note is None else f". {note}")
            )
        per_run_data[name] = per_run != supplied
        dimensions = layout
        for dimension, extent in zip(dimensions, per_run):
            if isinstance(dimension, IndexSum | IndexProduct):
                affine_equations.append((dimension, extent))
            if not isinstance(dimension, IndexVariable):
                continue
            fixed = extents.setdefault(dimension.name, (extent, name))
            if fixed[0] != extent:
                raise ValueError(
                    f"host datum {name!r} fixes extent {dimension.name!r} at "
                    f"{extent}, but {fixed[1]!r} fixes it at {fixed[0]}"
                )
        if value is not None and not _element_admits(element, value):
            raise TypeError(
                f"host datum {name!r} has dtype {value.dtype}, but the checked "
                f"program reads it at type {rendered}, whose elements are "
                f"{render_static(element)}"
            )
        if value is not None and name in nonnegative and bool((value < 0).any()):
            raise ValueError(f"host datum {name!r} must be a nonnegative integer")
        if value is not None:
            axes[name] = (
                element,
                tuple(IndexLiteral(value=extent, sort=NAT) for extent in supplied),
            )
    if affine_equations:
        for name, extent in infer_index_extents(
            affine_equations, {key: value for key, (value, _) in extents.items()}
        ).items():
            extents.setdefault(name, (extent, "checked affine shapes"))

    def resolved_size(bound: IndexTerm) -> int | None:
        """The size of a finite axis fixed by the data in this call."""
        if isinstance(bound, IndexLiteral) and isinstance(bound.value, int):
            return bound.value
        if isinstance(bound, IndexVariable) and bound.name in extents:
            return extents[bound.name][0]
        if isinstance(bound, IndexSum | IndexProduct) and all(
            variable.name in extents for variable in index_variables(bound)
        ):
            return evaluate_index(bound, lambda variable: extents[variable.name][0])
        return None

    if axes:
        # A datum's element type can depend on a different datum's width.
        # Resolve it only after reading every shape, regardless of order.
        for name, (element, shape) in axes.items():
            extent = fin_extent(element)
            if extent is not None and (size := resolved_size(extent)) is not None:
                sizes[name] = size
                if not isinstance(extent, IndexLiteral):
                    axes[name] = (fin_type(IndexLiteral(value=size, sort=NAT)), shape)
        _read_host_data(program, data, axes)
    for name, bounds in program.host_index_bounds.items():
        if name not in data:
            continue
        value = torch.as_tensor(data[name])
        for bound in bounds:
            size = resolved_size(bound)
            if size is None:
                continue
            if bool(((value < 0) | (value >= size)).any()):
                raise ValueError(
                    f"index datum {name!r} must contain indices in [0, {size})"
                )
            sizes[name] = min(size, sizes.get(name, size))
    return per_run_data, sizes


def _read_host_data(
    program: MonadicProgram | CheckedProgram,
    data: Mapping[str, GivenValue],
    given: Mapping[str, tuple[TypeExpr, tuple[IndexTerm, ...]]],
) -> None:
    """Hold each datum of numbers to its type at the host boundary.

    The datum's shape was already read, so it is held at the shape it is
    given in, and an element outside its type, as a number that is no
    position of ``Fin n``, is refused by `host_argument`, the boundary
    every entry reads its host values at.

    Parameters
    ----------
    program : MonadicProgram or CheckedProgram
        The program, whose ``host_entry`` and ``host_registry`` name its
        checked computation and declarations.
    data : Mapping[str, GivenValue]
        The supplied host data, by name.
    given : Mapping[str, tuple[TypeExpr, tuple[IndexTerm, ...]]]
        For each datum of numbers, its element type and the axes it is
        given over.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-argument``, at the program, naming the
        parameter and the type, if a datum does not inhabit its type.
    ValueError
        If the program has checked host data types but no checked
        computation, which a program the DSL compiler builds always has.
    """
    entry, registry = host_entry(program)
    numbers = NumberDomain()
    for name, (element, axes) in given.items():
        host_argument(
            entry,
            name,
            tensor_type(element, axes) if axes else element,
            data[name],
            registry,
            numbers,
            entry="program",
        )


def _run_data(
    program: MonadicProgram, data: Mapping[str, GivenValue], runs: int | None
) -> tuple[dict[str, GivenValue], dict[str, bool]]:
    """A call's host data in the form its runs read, checked at their types.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    data : Mapping[str, GivenValue]
        The host data, by name.
    runs : int or None
        The length of the input batch; None admits no run axis.

    Returns
    -------
    tuple[dict[str, GivenValue], dict[str, bool]]
        The data, each datum of numbers a tensor and each datum with no
        tensor form the one value every run shares; and, for each checked
        datum, whether it leads with the input batch's axis, which only a
        datum of numbers does.

    Raises
    ------
    ValueError, TypeError, ExecutionFailure
        If `check_host_data` refuses a datum.
    """
    per_run = check_host_data(program, data, runs=runs)
    held = dict(data)
    for name, given in per_run.items():
        expected = program.host_data_types[name]
        split = tensor_shape(expected)
        element = expected if split is None else split[0]
        if number_kind(element) is not None:
            held[name] = numbers_tensor(held[name])
        elif element != STRING:
            value = held[name] = nested_arrays(held[name])
            if given and isinstance(value, list | tuple):
                # one value per run is one value for a call of one run
                (held[name],) = value
                per_run[name] = False
    return held, per_run


def _compiled_datum(
    program: MonadicProgram, name: str, value: GivenValue, precision: torch.dtype
) -> CompiledDatum:
    """A run's host datum in the form the compiled runtime reads.

    Parameters
    ----------
    program : MonadicProgram
        The program, whose ``host_data_types`` give the checked types.
    name : str
        The datum's name.
    value : GivenValue
        The datum as the run is given it.
    precision : torch.dtype
        The run's working precision, at which a Python number is read as a
        real.

    Returns
    -------
    CompiledDatum
        A datum of numbers as the tensor `_run_data` gives, any other
        datum in the compiled runtime's form (`compiled_host_datum`).

    Raises
    ------
    TypeError
        If the datum does not read at its checked type.
    """
    expected = program.host_data_types.get(name)
    if expected is None:
        return value
    split = tensor_shape(expected)
    if number_kind(expected if split is None else split[0]) is not None:
        return value
    _, registry = host_entry(program)
    held = program.host_held_types.get(name, expected)
    return compiled_host_datum(expected, value, f"${name}", registry, held, precision)


def compiled_host_datum(
    type_: TypeExpr,
    value: GivenValue,
    path: str,
    registry: KernelRegistry,
    held: TypeExpr,
    precision: torch.dtype,
) -> CompiledDatum:
    """A structured host datum in the form the compiled runtime reads.

    The compiled runtime holds a record as the product of its fields in
    label order, and a record of one field as that field; a product as
    the tuple of its components; a number as a tensor; and a tensor whose
    elements are not numbers as the list of its items (nested once per
    axis), as a collection of such items evaluates. A tuple thus always
    means a product. A value of another type (text, a variant, a family
    value) is read in the form it is given.

    Parameters
    ----------
    type_ : TypeExpr
        The datum's checked type.
    value : GivenValue
        The datum, a tensor or parsed JSON (with arrays as lists or
        tuples), or a value of the core as the machine holds it.
    path : str
        The datum's path, ``$name`` then each field and position, for
        refusals.
    registry : KernelRegistry
        The module's declarations, at which an element of a variant, a
        family or a sum is held as the machine value it denotes, whether
        it is given in its JSON form or by its position.
    held : TypeExpr
        The type the compiled runtime holds the datum at, ``type_`` once
        its elements are erased: an element of a finite type held as an
        ``Int`` is read at ``type_`` and given as its position, and a
        tensor of them as the tensor of their positions.
    precision : torch.dtype
        The run's working precision, at which a Python number is read as a
        real.

    Returns
    -------
    CompiledDatum
        The datum in the compiled runtime's form.

    Raises
    ------
    TypeError
        If a record is not an object of exactly its fields, a tensor or a
        product is not an array, or a number is not a number.
    """
    rendered = render_static(type_)
    kind = number_kind(type_)
    if kind is not None:
        if isinstance(value, torch.Tensor):
            return value
        try:
            return torch.as_tensor(value, dtype=_DISCRETE_DTYPES.get(kind, precision))
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(
                f"host datum {path} is read at {rendered}, and {value!r} is not "
                f"one: {error}"
            ) from error
    value = nested_arrays(value)
    components = product_components(type_)
    if (isinstance(type_, RecordType) or components is not None) and isinstance(
        value, int
    ):
        # the element at a position, whose parts are then read in turn
        try:
            value = cast(GivenValue, typed_host_value(registry, type_, value, path))
        except HostValueError as error:
            raise TypeError(
                f"host datum {error.path} is read at {error.expected}: {error.detail}"
            ) from error
    if isinstance(type_, RecordType):
        if isinstance(value, RuntimeRecord):
            value = cast(GivenValue, dict(zip(value.labels, value.values, strict=True)))
        if not isinstance(value, Mapping):
            raise TypeError(
                f"host datum {path} is read at the record {rendered}, which is "
                "an object of its fields"
            )
        labels = [field.label for field in type_.row.fields]
        missing = [label for label in labels if label not in value]
        unknown = sorted(str(key) for key in value if key not in labels)
        if missing or unknown:
            parts = [
                *(["missing " + ", ".join(missing)] if missing else []),
                *(["unknown " + ", ".join(unknown)] if unknown else []),
            ]
            raise TypeError(
                f"host datum {path} is read at the record {rendered}: "
                + "; ".join(parts)
            )
        fields = tuple(
            compiled_host_datum(
                field.type,
                value[field.label],
                f"{path}.{field.label}",
                registry,
                within,
                precision,
            )
            for field, within in zip(
                type_.row.fields, _held_parts(held, len(type_.row.fields)), strict=True
            )
        )
        return fields[0] if len(fields) == 1 else fields
    if components is not None:
        if not isinstance(value, list | tuple) or len(value) != len(components):
            raise TypeError(
                f"host datum {path} is read at {rendered}, an array of "
                f"{len(components)} components"
            )
        return tuple(
            compiled_host_datum(
                component, item, f"{path}[{index}]", registry, within, precision
            )
            for index, (component, item, within) in enumerate(
                zip(components, value, _held_parts(held, len(components)), strict=True)
            )
        )
    shape = tensor_shape(type_)
    if shape is not None and shape[1] and shape[0] != STRING:
        element, dimensions = shape
        if not isinstance(value, list | tuple):
            raise TypeError(
                f"host datum {path} is read at {rendered}, an array of its items"
            )
        inner = tensor_type(element, dimensions[1:]) if dimensions[1:] else element
        held_shape = tensor_shape(held)
        held_element = held if held_shape is None else held_shape[0]
        within = (
            tensor_type(held_element, dimensions[1:])
            if dimensions[1:]
            else held_element
        )
        items = [
            compiled_host_datum(
                inner, item, f"{path}[{index}]", registry, within, precision
            )
            for index, item in enumerate(value)
        ]
        if held_element != INT:
            return items
        positions = [item for item in items if isinstance(item, torch.Tensor)]
        assert len(positions) == len(items), "positions are held as tensors"
        if positions:
            return torch.stack(positions)
        assert held_shape is not None, "a tensor's elements are held in a tensor"
        inner = (
            size.value if isinstance(size, IndexLiteral) else 0
            for size in held_shape[1][1:]
        )
        return torch.zeros((0, *inner), dtype=torch.long)
    try:
        element = typed_host_value(registry, type_, value, path, NumberDomain())
        if held == INT:
            tree = element_tree(type_, element, registry)
            return torch.tensor(element_ordinal(type_, tree, registry))
        return cast(CompiledDatum, element)
    except HostValueError as error:
        raise TypeError(
            f"host datum {error.path} is read at {error.expected}: {error.detail}"
        ) from error


def _held_parts(held: TypeExpr, count: int) -> tuple[TypeExpr, ...]:
    """The types a product's parts are held at.

    Parameters
    ----------
    held : TypeExpr
        The type the compiled runtime holds the product at.
    count : int
        The number of parts.

    Returns
    -------
    tuple[TypeExpr, ...]
        The components of ``held``; ``held`` itself for a record of one
        field, which is held as that field.
    """
    components = product_components(held)
    if count == 1 or components is None:
        return (held,) * count
    return components


def _string_shape(name: str, value: object, rendered: str) -> tuple[int, ...]:
    """The shape of a nested sequence of tokens.

    Parameters
    ----------
    name : str
        The datum's name, for the diagnostic.
    value : object
        The datum: a string, or a sequence (list or tuple) of data of one
        shape.
    rendered : str
        The checked type, for the diagnostic.

    Returns
    -------
    tuple[int, ...]
        The lengths of its nesting levels; empty for one string.

    Raises
    ------
    TypeError
        If a leaf is not a string.
    ValueError
        If the sequences at one level differ in length.
    """
    if isinstance(value, str):
        return ()
    if not isinstance(value, list | tuple):
        raise TypeError(
            f"host datum {name!r} holds {type(value).__name__}, but the checked "
            f"program reads it at type {rendered}, whose elements are strings"
        )
    shapes = {_string_shape(name, item, rendered) for item in value}
    if len(shapes) > 1:
        raise ValueError(
            f"host datum {name!r} holds sequences of different lengths, but the "
            f"checked program reads it at type {rendered}; a corpus takes "
            "sentences of one length"
        )
    inner = shapes.pop() if shapes else ()
    return (len(value), *inner)


def _matching_layout(
    supplied: tuple[int, ...],
    layouts: list[tuple[IndexTerm, ...]],
    runs: int | None,
) -> tuple[tuple[int, ...], tuple[IndexTerm, ...] | None]:
    """The first admissible layout a supplied shape inhabits.

    Parameters
    ----------
    supplied : tuple[int, ...]
        The datum's shape.
    layouts : list[tuple[IndexTerm, ...]]
        The checked shapes the datum may take, in order of preference.
    runs : int | None
        The input batch's length, whose axis the datum may lead with.

    Returns
    -------
    tuple[tuple[int, ...], tuple[IndexTerm, ...] | None]
        The datum's shape for one run and the layout it inhabits, or the
        supplied shape and ``None`` when it inhabits none.
    """
    for layout in layouts:
        candidates = [supplied]
        if (
            runs is not None
            and len(supplied) == len(layout) + 1
            and supplied[0] == runs
        ):
            candidates.append(supplied[1:])
        for per_run in candidates:
            if len(per_run) == len(layout) and all(
                not isinstance(dimension, IndexLiteral) or dimension.value == extent
                for dimension, extent in zip(layout, per_run)
            ):
                return per_run, layout
    return supplied, None


def run_program(
    program: MonadicProgram,
    x: torch.Tensor,
    observations: Mapping[str, GivenValue] | None = None,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Execute a program on the reference machine under the handler stack.

    An input of ``B`` rows is ``B`` independent runs of the whole program.
    Each run reads its slice of every value given one per run (a leading
    axis of length ``B``) and the whole of every value the runs share;
    the handlers on the stack are installed on every run, and the runs'
    outputs stack along a leading run axis. The runs of an input of more
    than one row are made at once, mapped over positions (`run_repeated`).

    Parameters
    ----------
    program : MonadicProgram
        Program to execute.
    x : torch.Tensor
        Program input. Shape ``(batch, ...)``.
    observations : Mapping[str, GivenValue] or None
        Values to condition observed sites on, keyed by site name.
        Undeclared keys are host data the program's steps read by name.

    Returns
    -------
    torch.Tensor or dict[str, torch.Tensor]
        The program's return value: the single returned variable, or the
        returned variables keyed by their labels.

    Raises
    ------
    ValueError
        If an observation names one variable of a destructuring draw,
        or a value is given for an occurrence of a scanned site the run
        never reaches.
    """
    if isinstance(program, CheckedProgram):
        # As in run_repeated, the checked computation owns the sites. Its
        # effects may depend on draws made earlier in this particular run.
        return program.rsample(x, observations=observations)
    sites, supplied, data = _split_observations(program, observations or {})
    runs = int(x.shape[0]) if x.dim() else 1
    data, per_run_data = _run_data(program, data, runs if x.dim() else None)
    kernel = _cached_kernel(program, tuple(sorted(data)))
    _check_sequence_layouts(kernel, sites)
    program._check_domain_input(x)
    check_input(program, x)
    if runs <= 1:
        run_sites = {
            label: _run_slice(kernel, label, value, 1, 0)
            for label, value in sites.items()
        }
        output, _ = _run_once(
            program, kernel, x, run_sites, supplied, data, per_run_data, 0, 1
        )
        return output
    return _first_repeat(
        _run_mapped(program, kernel, x, sites, supplied, data, per_run_data, 1)
    )


def run_repeated(
    program: MonadicProgram,
    x: torch.Tensor,
    repeats: int,
    observations: Mapping[str, GivenValue] | None = None,
    *,
    by_run: bool = False,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Make a call of a program many times over, every run independent.

    The ``repeats`` calls of ``B`` runs each are ``repeats * B``
    independent runs, made at once: the program runs once
    (`quivers._positions.map_runs`) on values that carry the run axis at
    the mapping's level, each run reading its call's row of the input
    and its entry of every value given one per run, and every draw is
    independent across the runs. A handler on the stack is installed on
    the run as on a run made alone; what it records it lists
    (`EffectHandler.positional_state`) and takes back with the run axis
    leading once the mapping is done, so no handler keeps a mapped tensor.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        The input of one call: ``B`` rows, or a single run's input.
    repeats : int
        The number of calls.
    observations : Mapping[str, GivenValue] or None
        The values given, as `run_program` takes them.
    by_run : bool
        Lay the return values out by run rather than by call.

    Returns
    -------
    torch.Tensor or dict[str, torch.Tensor]
        The calls' return values, stacked along a leading axis of length
        ``repeats`` ahead of what one call returns; or, ``by_run``, each
        run's along one leading axis of length ``repeats * B``, a value
        whose one run leads with the run axis held without it.

    Raises
    ------
    RefusedRunError
        If a check of its values refuses a run.
    ValueError
        If a value is refused as `run_program` refuses it.
    """
    if isinstance(program, CheckedProgram):
        rows = x if x.dim() else x.reshape(1)
        runs = rows.shape[0]
        given = host_observations(observations)
        if repeats != 1:
            given, per_run = run_layout(program, given, runs)
            given = {
                name: value.repeat(repeats, *([1] * (value.dim() - 1)))
                if isinstance(value, torch.Tensor) and per_run[name]
                else value
                for name, value in given.items()
            }
            rows = rows.repeat(repeats, *([1] * (rows.dim() - 1)))
        output = program.rsample(rows, observations=given)
        return output if by_run else output.reshape(repeats, runs, *output.shape[1:])
    sites, supplied, data = _split_observations(program, observations or {})
    runs = int(x.shape[0]) if x.dim() else 1
    data, per_run_data = _run_data(program, data, runs if x.dim() else None)
    kernel = _cached_kernel(program, tuple(sorted(data)))
    _check_sequence_layouts(kernel, sites)
    program._check_domain_input(x)
    check_input(program, x)
    return _run_mapped(
        program, kernel, x, sites, supplied, data, per_run_data, repeats, by_run
    )


def values_per_run(
    program: MonadicProgram, values: Mapping[str, GivenValue], runs: int
) -> dict[str, bool]:
    """Which values of a call of ``runs`` runs are given one per run.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    values : Mapping[str, GivenValue]
        The values given at sites and for let bindings, and the host
        data, by name, as `run_program` takes them.
    runs : int
        The number of runs of the call.

    Returns
    -------
    dict[str, bool]
        For each value, whether it is laid out one per run along a
        leading axis of length ``runs``, rather than shared by every run.

    Raises
    ------
    ValueError
        If a site's value is laid out neither way, or host data are
        refused as `run_program` refuses them.
    TypeError
        If host data have the wrong element type.
    """
    return run_layout(program, values, runs)[1]


def run_layout(
    program: MonadicProgram, values: Mapping[str, GivenValue], runs: int
) -> tuple[dict[str, GivenValue], dict[str, bool]]:
    """The values of a call as its runs read them, and which are per run.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    values : Mapping[str, GivenValue]
        The values given, as `values_per_run` takes them.
    runs : int
        The number of runs of the call.

    Returns
    -------
    tuple[dict[str, GivenValue], dict[str, bool]]
        The values, each datum of numbers a tensor and each datum with no
        tensor form the one value every run shares; and, for each value,
        whether it is laid out one per run. A value given per run is a
        tensor.

    Raises
    ------
    ValueError
        If a site's value is laid out neither way, or host data are
        refused as `run_program` refuses them.
    TypeError
        If host data have the wrong element type.
    """
    if isinstance(program, CheckedProgram):
        laid_out = program.laid_out(values, runs)
        return laid_out, {
            name: isinstance(value, torch.Tensor)
            and program._per_run(name, value, runs)
            for name, value in laid_out.items()
        }
    sites, supplied, data = _split_observations(program, values)
    data, per_run_data = _run_data(program, data, runs)
    kernel = _cached_kernel(program, tuple(sorted(data)))
    per_run = {
        label: _given_per_run(kernel, label, value, runs)
        for label, value in sites.items()
    }
    per_run |= {
        name: runs > 1 and value.dim() >= 1 and int(value.shape[0]) == runs
        for name, value in supplied.items()
    }
    # A datum the program does not type is one value every run shares.
    per_run |= {name: per_run_data.get(name, False) for name in data}
    return {**values, **data}, per_run


def _first_repeat(
    output: torch.Tensor | dict[str, torch.Tensor],
) -> torch.Tensor | dict[str, torch.Tensor]:
    """The one call of a repeated output.

    Parameters
    ----------
    output : torch.Tensor | dict[str, torch.Tensor]
        The output of one repeat, the repeat axis leading.

    Returns
    -------
    torch.Tensor | dict[str, torch.Tensor]
        The output without the repeat axis.
    """
    if isinstance(output, torch.Tensor):
        return output[0]
    return {key: value[0] for key, value in output.items()}


def _run_mapped(
    program: MonadicProgram,
    kernel: ProgramKernel,
    x: torch.Tensor,
    sites: dict[str, torch.Tensor],
    supplied: dict[str, torch.Tensor],
    data: dict[str, GivenValue],
    per_run_data: Mapping[str, bool],
    repeats: int,
    by_run: bool = False,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Make ``repeats`` calls of a program's runs at once, mapped over positions.

    See `run_repeated`.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    kernel : ProgramKernel
        Its encoding at the call's host data.
    x : torch.Tensor
        The input of one call.
    sites : dict[str, torch.Tensor]
        The values given at sites, for every run of a call.
    supplied : dict[str, torch.Tensor]
        The values given for let bindings.
    data : dict[str, GivenValue]
        The host data.
    per_run_data : Mapping[str, bool]
        Whether each host datum is given one value per run.
    repeats : int
        The number of calls.
    by_run : bool
        Lay the outputs out by run, as `run_repeated` describes.

    Returns
    -------
    torch.Tensor | dict[str, torch.Tensor]
        The outputs, the repeat axis leading what one call returns, or
        laid out by run.

    Raises
    ------
    RefusedRunError
        If a check of its values refuses a run.
    ValueError
        If a value is laid out neither one per run nor shared.
    """
    rows = x.dim() > 0
    runs = int(x.shape[0]) if rows else 1
    per_site = {
        label: _given_per_run(kernel, label, value, runs)
        for label, value in sites.items()
    }
    per_let = {
        name: runs > 1 and value.dim() >= 1 and int(value.shape[0]) == runs
        for name, value in supplied.items()
    }
    handlers = list(_handler_stack())
    axes: list[_RunAxis] = []

    def run(
        position: torch.Tensor,
    ) -> tuple[torch.Tensor | dict[str, torch.Tensor], list[list[torch.Tensor]]]:
        """Make the run at one position.

        Parameters
        ----------
        position : torch.Tensor
            The run's index among the runs of its call, a scalar.

        Returns
        -------
        tuple[torch.Tensor | dict[str, torch.Tensor], list[list[torch.Tensor]]]
            The run's output, and what each handler recorded.
        """
        run_sites = {
            label: _run_value(
                kernel,
                label,
                value[position] if per_site[label] else value,
                per_site[label],
            )
            for label, value in sites.items()
        }
        run_supplied = {
            name: value[position].unsqueeze(0) if per_let[name] else value
            for name, value in supplied.items()
        }
        run_data = {
            name: value[position].unsqueeze(0)
            if isinstance(value, torch.Tensor) and per_run_data.get(name, False)
            else value
            for name, value in data.items()
        }
        output, axis = _run_once(
            program,
            kernel,
            x[position].unsqueeze(0) if rows else x,
            run_sites,
            run_supplied,
            run_data,
            per_run_data,
            0,
            runs,
            position=position,
        )
        axes.append(axis)
        return output, [handler.positional_state() for handler in handlers]

    positions = torch.arange(runs, device=x.device).repeat(repeats)
    output, records = map_runs(run, positions)
    for handler, record in zip(handlers, records, strict=True):
        handler.adopt_positional_state(record, repeats * runs)
    (axis,) = axes

    def stacked(name: str, value: torch.Tensor) -> torch.Tensor:
        """One returned variable's runs, as `run_program` returns a call's.

        Parameters
        ----------
        name : str
            The returned variable.
        value : torch.Tensor
            Its value in each run, the run axis leading.

        Returns
        -------
        torch.Tensor
            The calls along a leading axis: a call of one run returns the
            run's value; a call of many joins its runs along a value's own
            run axis when it has one, else along a new one.
        """
        carries = axis.carries(program, name)
        if by_run:
            if carries:
                return value.reshape(repeats * runs, *value.shape[2:])
            return value
        if runs == 1:
            return value.reshape(repeats, *value.shape[1:])
        if carries:
            return value.reshape(repeats, runs, *value.shape[2:])
        return value.reshape(repeats, runs, *value.shape[1:])

    if program._return_is_single:
        assert isinstance(output, torch.Tensor)
        return stacked(program._return_vars[0], output)
    assert isinstance(output, dict)
    keys = program._return_labels if program._return_labels else program._return_vars
    return {
        key: stacked(name, output[key])
        for key, name in zip(keys, program._return_vars, strict=True)
    }


def _given_per_run(
    kernel: ProgramKernel, label: str, value: torch.Tensor, runs: int
) -> bool:
    """Whether a site's value is given once per run of a call.

    A site's value for a call of ``runs`` runs is laid out either one
    value per run, along a leading axis of length ``runs`` ahead of the
    value one run takes, or as one value every run shares.

    Parameters
    ----------
    kernel : ProgramKernel
        The program's encoding, which names each site's morphism.
    label : str
        The site's label or occurrence address.
    value : torch.Tensor
        The value given.
    runs : int
        The number of runs.

    Returns
    -------
    bool
        ``True`` for one value per run.

    Raises
    ------
    ValueError
        If the value is laid out neither way.
    """
    morphism = _site_morphism(kernel, label)
    leading = runs > 1 and value.dim() >= 1 and int(value.shape[0]) == runs
    if label in kernel.scanned:
        if leading:
            return True
        if value.dim() >= 2 and value.shape[0] == 1:
            return False
        raise ValueError(
            f"stacked site {label!r} has shape {tuple(value.shape)}; "
            f"give a leading run axis of length 1 or {runs} before its "
            "occurrences"
        )
    if isinstance(morphism, MarginalizedFactor):
        # The rows a marginalized block observes, which the block's
        # integrated score reads: one set per run along a leading axis
        # of length ``runs``, or one set every run shares.
        rank = 1 if morphism.value_rank is None else morphism.value_rank
        return leading and value.dim() > rank
    if isinstance(morphism, PlateDraw | VectorisedObserve):
        single = _plated_numel(morphism)
        if leading and value.numel() == runs * single:
            return True
        if value.numel() == single or runs == 1:
            return False
        layout = f"{single} elements, or {runs} runs of {single}"
    else:
        single = _event_numel(morphism)
        if single is not None and value.numel() == single or runs == 1:
            return False
        if leading and (single is None or value.numel() == runs * single):
            return True
        layout = (
            f"{runs} runs of one value"
            if single is None
            else f"{single} elements, or {runs} runs of {single}"
        )
    raise ValueError(
        f"site {label!r} has a value of shape {tuple(value.shape)}, but an input "
        f"of {runs} rows runs the program {runs} times, so its value has "
        f"{layout}"
    )


def _run_value(
    kernel: ProgramKernel, label: str, value: torch.Tensor, per_run: bool
) -> torch.Tensor:
    """One run's value of a site, at the layout the run takes it in.

    A plated site's one-run value holds its plate's rows; any other
    site's leads with a run axis of length one.

    Parameters
    ----------
    kernel : ProgramKernel
        The program's encoding, which names each site's morphism.
    label : str
        The site's label or occurrence address.
    value : torch.Tensor
        The run's entry of a value given per run, or the value every run
        shares.
    per_run : bool
        Which of the two it is.

    Returns
    -------
    torch.Tensor
        The run's value.
    """
    if label in kernel.scanned:
        return value.unsqueeze(0) if per_run else value
    morphism = _site_morphism(kernel, label)
    if isinstance(morphism, MarginalizedFactor):
        return value
    if isinstance(morphism, PlateDraw | VectorisedObserve):
        if per_run or value.numel() == _plated_numel(morphism):
            return _plated_value(morphism, value)
        return value
    if per_run:
        return value.unsqueeze(0)
    single = _event_numel(morphism)
    if single is None or value.numel() != single:
        return value
    # One value every run shares, at one run's layout: led by the run
    # axis of length one.
    led = value.dim() >= 1 and int(value.shape[0]) == 1
    if led and not _declared_event(morphism, value):
        return value
    return value.unsqueeze(0)


def _run_slice(
    kernel: ProgramKernel, label: str, value: torch.Tensor, runs: int, index: int
) -> torch.Tensor:
    """One run's value of a site given for every run of a call.

    Parameters
    ----------
    kernel : ProgramKernel
        The program's encoding, which names each site's morphism.
    label : str
        The site's label or occurrence address.
    value : torch.Tensor
        The value given, in a layout `_given_per_run` describes.
    runs : int
        The number of runs.
    index : int
        The run.

    Returns
    -------
    torch.Tensor
        The run's value, at the layout `_run_value` gives it.

    Raises
    ------
    ValueError
        If the value is laid out neither way.
    """
    per_run = _given_per_run(kernel, label, value, runs)
    return _run_value(kernel, label, value[index] if per_run else value, per_run)


def _site_carries(kernel: ProgramKernel, label: str, value: torch.Tensor) -> bool:
    """Whether one run's given value of a site leads with the run axis.

    Parameters
    ----------
    kernel : ProgramKernel
        The program's encoding, which names each site's morphism.
    label : str
        The site's label.
    value : torch.Tensor
        The run's value, as `_run_slice` lays it out.

    Returns
    -------
    bool
        ``False`` for a plated site and for an observation laid out
        along rows, whose element count is not one draw's; ``True`` for
        one draw led by the run axis.
    """
    if label in kernel.scanned:
        return True
    morphism = _site_morphism(kernel, label)
    if _plated(morphism):
        return False
    single = _event_numel(morphism)
    if single is None:
        return value.dim() >= 1 and int(value.shape[0]) == 1
    return value.numel() == single and value.dim() >= 1 and int(value.shape[0]) == 1


def _run_at_position(
    kernel: ProgramKernel,
    label: str,
    value: torch.Tensor,
    runs: int,
    position: torch.Tensor,
) -> torch.Tensor:
    """One mapped run's value of a site given for every run of a call.

    `_run_slice` at a run's index that is a position of a mapping: a
    value laid out one per run is read at the position.

    Parameters
    ----------
    kernel : ProgramKernel
        The program's encoding, which names each site's morphism.
    label : str
        The site's label or occurrence address.
    value : torch.Tensor
        The value given, in a layout `_given_per_run` describes.
    runs : int
        The number of runs.
    position : torch.Tensor
        The run's index, a scalar at the mapping's level.

    Returns
    -------
    torch.Tensor
        The run's value, at the layout `_run_value` gives it.

    Raises
    ------
    ValueError
        If the value is laid out neither way.
    """
    per_run = _given_per_run(kernel, label, value, runs)
    return _run_value(kernel, label, value[position] if per_run else value, per_run)


def _given_dtypes(value: CompiledDatum) -> Iterator[torch.dtype]:
    """The floating dtypes of the tensors a given value holds.

    Parameters
    ----------
    value : CompiledDatum
        A value given to a run: a tensor, or a value with tensors inside it,
        such as a list of records.

    Yields
    ------
    torch.dtype
        The dtype of each floating tensor. A Python number has no precision
        and yields none, and neither does a law, which has its own numbers.
    """
    match value:
        case torch.Tensor():
            if value.is_floating_point():
                yield value.dtype
        case Mapping():
            for field in value.values():
                yield from _given_dtypes(field)
        case tuple() | list():
            for item in value:
                yield from _given_dtypes(item)
        case RuntimeRecord():
            for held in value.values:
                yield from _given_dtypes(cast(CompiledDatum, held))
        case RuntimeConstructor():
            for held in value.fields:
                yield from _given_dtypes(cast(CompiledDatum, held))
        case RuntimeVariant() | RuntimeInjection():
            yield from _given_dtypes(cast(CompiledDatum, value.payload))


def _run_once(
    program: MonadicProgram,
    kernel: ProgramKernel,
    x: torch.Tensor,
    sites: dict[str, torch.Tensor],
    supplied: dict[str, torch.Tensor],
    data: dict[str, GivenValue],
    per_run_data: Mapping[str, bool],
    run_index: int,
    runs: int,
    *,
    position: torch.Tensor | None = None,
) -> tuple[torch.Tensor | dict[str, torch.Tensor], _RunAxis]:
    """Execute one run of a program on the reference machine.

    With ``position``, the run is one of the call's ``runs`` runs mapped
    over positions (`_run_mapped`): the run is the only one its handlers
    see, and a value a handler holds for every run of the call is read
    at the position.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    kernel : ProgramKernel
        Its encoding at the run's host data.
    x : torch.Tensor
        The run's input, one row.
    sites : dict[str, torch.Tensor]
        The run's values at declared sites.
    supplied : dict[str, torch.Tensor]
        The run's values standing in for let bindings.
    data : dict[str, GivenValue]
        The run's host data.
    per_run_data : Mapping[str, bool]
        Whether each checked host datum was given one value per run; a
        datum the program does not type is one value every run shares.
    run_index : int
        The run's position among the call's runs.
    runs : int
        The number of runs the call makes.
    position : torch.Tensor | None
        The run's index among the call's runs, a scalar at the mapping's
        level, for a run mapped over positions.

    Returns
    -------
    tuple[torch.Tensor | dict[str, torch.Tensor], _RunAxis]
        The run's output and the classification of its bindings.

    Raises
    ------
    ValueError
        If a value is given for an occurrence of a scanned site the run
        never reaches.
    """
    axis = _RunAxis(program, {name: per_run_data.get(name, False) for name in data})
    for label, value in sites.items():
        if "@" not in label:
            axis.given(program, label, _site_carries(kernel, label, value))
    given = (
        *sites.values(),
        *supplied.values(),
        *(value for name, value in data.items() if name not in kernel.weights),
    )
    precision = literal_dtype_for(
        x.dtype, *(dtype for value in given for dtype in _given_dtypes(value))
    )
    read = {
        name: _compiled_datum(program, name, data[name], precision)
        for name in kernel.data
        if name not in sites
    }
    run = RunContext(
        kernel=kernel,
        literal_dtype=precision,
        validator=host_value,
        observations=_observations_in_visit_order(kernel, dict(sites)),
        supplied=supplied,
        run_index=run_index if position is None else 0,
        runs=runs if position is None else 1,
        slice_value=(
            (lambda label, value: _run_slice(kernel, label, value, runs, run_index))
            if position is None
            else (
                lambda label, value: _run_at_position(
                    kernel, label, value, runs, position
                )
            )
        ),
        run_entry=run_entry_of(run_index if position is None else position, runs),
        carries_run_axis=axis.carries,
        site_carries_run_axis=axis.site,
    )
    stack = list(_handler_stack())
    steps = _HostSteps(run, x, axis)
    result_type = kernel.result_type

    def record(request: RuntimeRequest, weight: object) -> None:
        """Record a contribution reaching the accumulator.

        Parameters
        ----------
        request : RuntimeRequest
            The score request.
        weight : object
            The contribution.
        """
        assert isinstance(weight, torch.Tensor | float | int)
        run.contributions.append(
            Contribution(
                key=run.key_of(request),
                role=request.core.origin.origin.role,
                weight=torch.as_tensor(weight),
                path=request.core.origin.origin.structural_path,
                derived=bool(request.core.origin.parents),
            )
        )

    accumulator, _ = score_handler(
        answer_type=result_type, observer=record, key="run-accumulator"
    )
    score_installations = [Installation(instance=kernel.score, runtime=accumulator)]
    random_installations: list[Installation] = []
    param_installations: list[Installation] = []
    user_random: list[Installation] = []
    step_observers: list[Installation] = []
    step_instances = {item.entry.instance for item in kernel.module.instances}
    finishers: list[EffectHandler] = []
    for handler in stack:
        for installation in handler.install(run):
            if installation.instance is kernel.score:
                score_installations.append(installation)
            elif installation.instance is kernel.random:
                user_random.append(installation)
            elif installation.instance is kernel.param:
                param_installations.append(installation)
            elif installation.instance.entry.instance in step_instances:
                step_observers.append(installation)
            else:
                raise ValueError(
                    f"{type(handler).__name__} installs on an instance the run "
                    "does not serve"
                )
        finishers.append(handler)
    random_installations.append(
        Installation(
            instance=kernel.random,
            runtime=draw_scoring_handler(
                score_instance=kernel.score.entry.instance,
                result_validator=host_value,
                answer_type=result_type,
                key="run-draw",
            ),
        )
    )
    if sites or any(
        isinstance(step.spec, Observe)
        and len(step.spec.names) == 1
        and step.spec.names[0] in step.environment
        for step in kernel.steps
    ):
        run.observations.update(
            {
                label: _canonical(_site_morphism(kernel, label), value)
                for label, value in run.observations.items()
            }
        )
        random_installations.append(
            Installation(
                instance=kernel.random,
                runtime=condition_handler(
                    run.observations,
                    score_instance=kernel.score.entry.instance,
                    result_validator=host_value,
                    missing=MissingValuePolicy.FORWARD,
                    extra=ExtraValuePolicy.IGNORE,
                    answer_type=result_type,
                    key="run-observations",
                ),
            )
        )
    random_installations.extend(user_random)
    store = run.parameters
    for step in kernel.steps:
        if step.kind != "draw" or step.site is None:
            continue
        assert isinstance(step.spec, Draw | Observe)
        morphism = step.program.step_module(step.spec)
        assert isinstance(morphism, ContinuousMorphism)
        for name, parameter in morphism.named_parameters():
            store[f"{step.site}.{name}"] = parameter
    param_installations.insert(
        0,
        Installation(
            instance=kernel.param,
            runtime=param_handler(
                lambda name, _request: store[name],
                result_validator=host_value,
                answer_type=result_type,
                key="run-parameters",
            ),
        ),
    )
    step_installations: list[Installation] = []
    served: dict[EffectInstanceId, dict[str, HostStep]] = {}
    for step in kernel.steps:
        served.setdefault(step.instance, {})[step.address] = step
    for instance in kernel.module.instances:
        group = served.get(instance.entry.instance)
        if group is None:
            continue
        # The steps of an instance have one interface and one role.
        shared = next(iter(group.values()))
        step_installations.append(
            Installation(
                instance=instance,
                runtime=compute_handler(
                    steps.serving(group),
                    effect=shared.effect,
                    result_validator=host_value,
                    introduced=(
                        EffectRow(entries=(kernel.param.entry,))
                        if shared.role == "draw"
                        else EffectRow()
                    ),
                    answer_type=result_type,
                    key=f"run-{instance.name}",
                ),
            )
        )
    # A handler is installed only over an effect the entry performs:
    # a program with no draw performs neither Random nor Param, and
    # one with no draw and no score step performs no Score either.
    has_draws = any(step.kind == "draw" for step in kernel.steps)
    entry = kernel.module.computations[0]
    performs_score = entry.type.effects.lookup(kernel.score.entry.instance) is not None
    if not has_draws:
        random_installations = []
        param_installations = []
        if not performs_score:
            score_installations = []
    installations = [
        installation.named(f"{installation.runtime.definition.name}#{position}")
        for position, installation in enumerate(
            [
                *score_installations,
                *random_installations,
                *param_installations,
                *step_installations,
                *step_observers,
            ]
        )
    ]
    module, registry = _checked_run_module(program, kernel, installations)
    wrapper = module.computations[-1]
    body, parameters = wrapper.body, wrapper.parameters
    arguments = [
        x,
        *(sites[name] if name in sites else read[name] for name in kernel.data),
    ]
    attachments = RuntimeAttachments()
    for installation in installations:
        attachments.bind_handler(installation.runtime)
    evaluator = Evaluator(
        attachments, module=module, type_validator=lambda _type: host_value
    )
    # The run owns its handlers: a program a host step runs in turn (a
    # score closing over another program's joint, a sub-program drawn as
    # a step) is a separate invocation, whose sites this run's handlers
    # neither observe nor condition. The stack is cleared for the
    # evaluation and restored after it.
    active = _handler_stack()
    entered = active[:]
    active.clear()
    try:
        output = evaluator.evaluate_validated(
            body, registry, dict(zip(parameters, arguments, strict=True))
        )
    finally:
        active.extend(entered)
    for handler in finishers:
        handler.finish(run, output)
    if program._return_is_single:
        assert isinstance(output, torch.Tensor)
        return output, axis
    assert isinstance(output, tuple)
    keys = program._return_labels if program._return_labels else program._return_vars
    return {key: value for key, value in zip(keys, output, strict=True)}, axis


def sample_program(
    program: MonadicProgram,
    x: torch.Tensor,
    sample_shape: torch.Size = torch.Size(),
    observations: Mapping[str, GivenValue] | None = None,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Run a program forward under the handler stack, with sample dimensions.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        Program input. Shape ``(batch, ...)``.
    sample_shape : torch.Size
        Leading sample dimensions. Each element of the shape is one
        independent run of the program; the returned values stack the
        runs ahead of their batch axis. The runs are mapped at once, so
        each site takes all of its draws from the stream together: the
        same seed and shape reproduce them exactly, and more runs do not
        extend fewer.
    observations : Mapping[str, GivenValue] or None
        Values to condition observed sites on, keyed by site name, and
        host data the steps read by name.

    Returns
    -------
    torch.Tensor or dict[str, torch.Tensor]
        The program's return value, with ``sample_shape`` in front.
    """
    if not sample_shape:
        return run_program(program, x, observations)
    count = 1
    for extent in sample_shape:
        count *= int(extent)
    output = run_repeated(program, x, count, observations)
    if isinstance(output, torch.Tensor):
        return output.reshape(*sample_shape, *output.shape[1:])
    return {
        key: value.reshape(*sample_shape, *value.shape[1:])
        for key, value in output.items()
    }


def _mapped_joint(
    program: MonadicProgram, x: torch.Tensor, values: Mapping[str, torch.Tensor]
) -> torch.Tensor | None:
    """The joint of every run of a call, scored in one run over them all.

    The runs are scored together, each value given per run mapped along
    the run axis, when every step declares that it can be evaluated at
    many positions, none draws at random, no host datum and no fixed site
    value is given per run, and no handler on the stack does more than fix
    sites. Each run's joint is then its own up to rounding, and a run that
    raises raises its own error.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        Program input, one row per run.
    values : Mapping[str, torch.Tensor]
        The values given, as `log_joint` takes them.

    Returns
    -------
    torch.Tensor | None
        The joint log density of each run, or ``None`` when the runs are
        scored by running them: also inside an
        evaluation at many positions, which the runs are then part of.

    Raises
    ------
    ValueError
        If a value is refused as `run_program` refuses it.
    Exception
        The error the first run to fail raises.
    """
    runs = int(x.shape[0]) if x.dim() else 1
    fixed = fixed_site_values()
    if runs <= 1 or fixed is None or evaluating():
        return None
    sites, supplied, data = _split_observations(program, values)
    per_run_data = check_host_data(program, data, runs=runs)
    if any(per_run_data.values()):
        return None
    kernel = _cached_kernel(program, tuple(sorted(data)))
    _check_sequence_layouts(kernel, values)
    if any(
        _given_per_run(kernel, label, value, runs)
        for label, value in fixed.items()
        if _site_morphism(kernel, label) is not None
    ):
        return None
    per_run = {
        label: _given_per_run(kernel, label, value, runs)
        for label, value in sites.items()
    } | {
        name: value.dim() >= 1 and int(value.shape[0]) == runs
        for name, value in supplied.items()
    }
    varying = {name for name, given in per_run.items() if given}
    entry = {INPUT_NAME, *(program._params or ())}
    if batching_obstacles(
        program, varying | entry, {*values, *fixed}
    ) or draws_at_random(program):
        return None

    def run_values(
        of: Callable[[str, torch.Tensor], torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """One run's values.

        Parameters
        ----------
        of : Callable[[str, torch.Tensor], torch.Tensor]
            The run's entry of a value given per run.

        Returns
        -------
        dict[str, torch.Tensor]
            The values at one run's layout.
        """
        own = {
            label: _run_value(
                kernel,
                label,
                of(label, value) if per_run[label] else value,
                per_run[label],
            )
            for label, value in sites.items()
        }
        lets = {
            name: of(name, value).unsqueeze(0) if per_run[name] else value
            for name, value in supplied.items()
        }
        return own | lets | dict(data)

    def joint(run: tuple[torch.Tensor, dict[str, torch.Tensor]]) -> torch.Tensor:
        """The joint of one run.

        Parameters
        ----------
        run : tuple[torch.Tensor, dict[str, torch.Tensor]]
            The run's input row and its entries of the values given per
            run.

        Returns
        -------
        torch.Tensor
            The joint, a scalar.
        """
        row, own = run
        one = run_values(lambda name, _value: own[name])
        return log_joint(program, row.unsqueeze(0), one).squeeze(0)

    given = {**sites, **supplied}
    mapped = map_positions(joint, (x, {name: given[name] for name in varying}))
    if not bool(mapped.accepted.all()):
        index = int((~mapped.accepted).nonzero()[0])
        log_joint(
            program,
            x[index : index + 1],
            run_values(lambda _name, value: value[index]),
        )
        raise RuntimeError(
            f"run {index} passes every check alone that it fails among {runs} runs"
        )
    return mapped.values


def log_joint(
    program: MonadicProgram,
    x: torch.Tensor,
    intermediates: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """The joint log density of a program at values for all of its draws.

    The program runs on the reference machine under the handler stack
    with every draw conditioned on its given value. An input of ``B``
    rows is ``B`` independent runs of the whole program, and the joint
    is one number per run: the sum of that run's site densities. The
    joint of all the runs together is the sum of the result.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        Program input. Shape ``(batch, ...)``.
    intermediates : Mapping[str, torch.Tensor]
        A value for every draw the program makes, keyed by variable
        name or by return label, together with any host data its steps
        read by name. A value is given either once per run, along a
        leading axis of length ``B``, or once for every run to share.

    Returns
    -------
    torch.Tensor
        The joint log density of each run, shaped ``(B,)``.

    Raises
    ------
    KeyError
        If a draw the program makes is given no value.
    """
    if isinstance(program, CheckedProgram):
        return program.log_joint(x, intermediates)
    values = dict(intermediates)
    if program._return_labels:
        for label, name in zip(
            program._return_labels, program._return_vars, strict=True
        ):
            if label in values and name not in values:
                values[name] = values[label]
    check_input(program, x)
    mapped = _mapped_joint(program, x, values)
    if mapped is not None:
        return mapped
    with TraceHandler() as handler:
        run_program(program, x, values)
    for name, site in handler.trace.sites.items():
        if (
            site.sampleable is not None
            and not site.is_observed
            and not site.is_deterministic
        ):
            raise KeyError(name)
    return handler.total_log_joint(x.device)


class _ReferenceEvaluator:
    """The reference machine as the evaluator programs run through."""

    def sample_program(
        self,
        program: MonadicProgram,
        x: torch.Tensor,
        sample_shape: torch.Size,
        observations: Mapping[str, GivenValue] | None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Run the program forward; see `sample_program`.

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
        return sample_program(program, x, sample_shape, observations)

    def log_joint(
        self,
        program: MonadicProgram,
        x: torch.Tensor,
        intermediates: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Score the program; see `log_joint`.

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
            The joint log density.
        """
        return log_joint(program, x, intermediates)


#: The reference machine: the meaning of a program's runs, which the
#: compiled evaluator (`quivers.effects.joint_plan`) reproduces and
#: defers to for the runs it does not compile.
REFERENCE_EVALUATOR = _ReferenceEvaluator()

__all__ = [
    "run_program",
]
