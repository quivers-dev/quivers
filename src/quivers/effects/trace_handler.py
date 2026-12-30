"""Trace handler: records every site the program visits.

`TraceHandler` installs an observing handler of the program's ``random``
instance and of its let and score steps at its position on the stack, so
it records each site's value as the handlers outside it answered it and
sees no site a handler inside it hid. A site's density is read after the
run from the contributions that reached the run's accumulator under the
site's provenance, after every score transformer on the stack. The thin
`quivers.inference.trace.trace` wrapper stacks this handler on and returns
its accumulated `Trace`.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from typing import cast

import torch

from quivers.continuous.program_steps import Let, Score
from quivers.continuous.plate import PlateDraw
from quivers.continuous.tensor_backend import site_morphism
from quivers.effects.base import EffectHandler, Installation, RunContext
from quivers.effects.program_module import HostStep
from quivers.effects.sites import TorchSampleable
from quivers.effects.trace_types import SampleSite, Trace
from quivers.effects.units import SiteUnits
from quivers.qiec.distributions import RuntimeDistribution
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeInjection
from quivers.qiec.structured_sampleables import FiniteSampleable
from quivers.qiec.builtins import (
    COMPUTE_APPLY,
    ExtraValuePolicy,
    MissingValuePolicy,
    RANDOM,
    RANDOM_SAMPLE,
    SiteOccurrences,
    TraceEvent,
    TraceRecorder,
    condition_handler,
    trace_handler,
)


def _occurrences(drawn: list[SampleSite]) -> list[SampleSite]:
    """Name each site a run reached by its label and its occurrence.

    A label the run reached once names its site. A label it reached more
    than once, as a recursion or a repeated call reaches the sites of its
    body, names each occurrence ``"<label>@<n>"`` in the order the run
    reached them, from zero, which is how a replay addresses them; no
    occurrence takes the bare label, so none is mistaken for another.

    Parameters
    ----------
    drawn : list[SampleSite]
        The sites in the order the run reached them, named by label.

    Returns
    -------
    list[SampleSite]
        The same sites, each named uniquely.
    """
    counts: dict[str, int] = {}
    for site in drawn:
        counts[site.name] = counts.get(site.name, 0) + 1
    seen: dict[str, int] = {}
    named: list[SampleSite] = []
    for site in drawn:
        if counts[site.name] == 1:
            named.append(site)
            continue
        occurrence = seen.get(site.name, 0)
        seen[site.name] = occurrence + 1
        named.append(site.with_(name=f"{site.name}@{occurrence}"))
    return named


def stacked_occurrences(
    name: str,
    indices: list[tuple[int, ...]],
    values: list[object],
    leads: bool,
) -> object:
    """Lay the occurrences of a stacked site or binding out by their indices.

    Parameters
    ----------
    name : str
        The site or binding, for the diagnostic.
    indices : list[tuple[int, ...]]
        Each occurrence's index, one entry per enclosing traversal or loop.
    values : list[object]
        Each occurrence's value, in the same order.
    leads : bool
        Whether each value leads with the run axis, which the stacked
        value keeps first.

    Returns
    -------
    object
        A tensor with one occurrence axis per level, after the run axis
        when the values lead with one, for tensor values; nested lists,
        one level per occurrence axis, otherwise.

    Raises
    ------
    ValueError
        If the occurrences do not fill a rectangular layout, as when an
        inner loop's trip count differs between iterations of an outer
        one.
    """
    extents = tuple(
        max(index[level] for index in indices) + 1 for level in range(len(indices[0]))
    )
    ordered = sorted(zip(indices, values, strict=True), key=lambda item: item[0])
    if [index for index, _ in ordered] != list(
        itertools.product(*(range(extent) for extent in extents))
    ):
        raise ValueError(
            f"{name!r} occurs a different number of times in different "
            f"iterations of an enclosing traversal or loop, so its occurrences "
            f"have no rectangular layout"
        )
    laid = [value for _, value in ordered]
    if not all(isinstance(value, torch.Tensor) for value in laid):
        return _nested(laid, extents)
    tensors = [cast(torch.Tensor, value) for value in laid]
    axis = 1 if leads else 0
    flat = torch.stack(tensors, dim=axis)
    shape = tuple(flat.shape)
    return flat.reshape((*shape[:axis], *extents, *shape[axis + 1 :]))


def _nested(values: list[object], extents: tuple[int, ...]) -> list[object]:
    """Lay values out in nested lists, one level per extent.

    Parameters
    ----------
    values : list[object]
        The values, in row-major order of ``extents``.
    extents : tuple[int, ...]
        The extent of each level, outermost first.

    Returns
    -------
    list[object]
        The values nested level by level.
    """
    if len(extents) == 1:
        return list(values)
    width = len(values) // extents[0]
    return [
        _nested(values[row * width : (row + 1) * width], extents[1:])
        for row in range(extents[0])
    ]


class TraceHandler(EffectHandler):
    """Record every site visited during a program's execution.

    Produces a `Trace` whose ``sites`` dict is keyed by variable name,
    whose ``output`` is the program's return value, and whose
    ``log_joint`` is the sum of every site's ``log_prob``. A call on an
    input of ``B`` rows makes ``B`` independent runs: the trace records
    each run's sites and lays them out along a leading run axis, so a
    site's ``log_prob`` holds one density per run, shape ``(B,)``, and
    its ``value`` holds one value per run (a plated site's rows after
    the run axis). A `TraceHandler` is single-use: run the program under
    one instance, read its trace, then discard.

    Parameters
    ----------
    occurrence_values : dict[str, torch.Tensor] or None
        Explicitly addressed values to condition during single-run replay.
    retain_occurrences : bool
        Keep the separate laws and values of stacked sites for single-run
        source replay.
    """

    def __init__(
        self,
        *,
        occurrence_values: dict[str, torch.Tensor] | None = None,
        retain_occurrences: bool = False,
    ) -> None:
        self.trace: Trace = Trace()
        self._occurrence_values = {} if occurrence_values is None else occurrence_values
        self._retain_occurrences = retain_occurrences
        self._recorder = TraceRecorder()
        self._steps: dict[str, HostStep] = {}
        self._run_sites: list[dict[str, SampleSite]] = []
        self._run_axes: dict[str, bool] = {}
        # The runs a mapped call made at once, whose sites the trace holds
        # one per run along the leading axis; zero for runs made one by one.
        self._mapped_runs = 0
        self._score_dtype: torch.dtype | None = None
        # What each tensor `positional_state` listed is: the site, and the
        # field of the site it holds.
        self._positional_layout: list[tuple[str, str, int]] = []

    def install(self, run: RunContext) -> tuple[Installation, ...]:
        """Install observers of the sites and of the let and score steps.

        Parameters
        ----------
        run : RunContext
            The run being prepared.

        Returns
        -------
        tuple[Installation, ...]
            One forwarding observer of the ``random`` instance and one of
            each ``Compute`` instance the let and score steps perform on.
        """
        kernel = run.kernel
        self._recorder = TraceRecorder()
        installations = [
            Installation(
                instance=kernel.random,
                runtime=trace_handler(
                    RANDOM,
                    (RANDOM_SAMPLE,),
                    self._recorder,
                    validators={RANDOM_SAMPLE: run.validator},
                    answer_type=run.result_type,
                    key=f"trace-random-{id(self):x}",
                ),
            )
        ]
        if self._occurrence_values:
            # The trace observer is installed inside this condition, so
            # it records the conditioned answer and its score.
            installations.insert(
                0,
                Installation(
                    instance=kernel.random,
                    runtime=condition_handler(
                        cast(Mapping[object, object], self._occurrence_values),
                        score_instance=kernel.score.entry.instance,
                        result_validator=run.validator,
                        missing=MissingValuePolicy.FORWARD,
                        extra=ExtraValuePolicy.ERROR,
                        answer_type=run.result_type,
                        key=f"trace-condition-{id(self):x}",
                        at_run=run.select_run,
                        explicit_occurrences=True,
                    ),
                ),
            )
        bindings = [step for step in kernel.steps if step.role == "binding"]
        self._steps = {step.address: step for step in bindings}
        observed = {step.instance: step for step in bindings}
        for instance in kernel.module.instances:
            step = observed.get(instance.entry.instance)
            if step is None:
                continue
            installations.append(
                Installation(
                    instance=instance,
                    runtime=trace_handler(
                        step.effect,
                        (COMPUTE_APPLY,),
                        self._recorder,
                        validators={COMPUTE_APPLY: run.validator},
                        answer_type=run.result_type,
                        key=f"trace-step-{instance.name}-{id(self):x}",
                    ),
                )
            )
        return tuple(installations)

    def finish(self, run: RunContext, output: object) -> None:
        """Build the trace from the recorded events and the run's contributions.

        Parameters
        ----------
        run : RunContext
            The run, with every contribution the accumulator received.
        output : object
            The program's output, which the trace does not read; the
            wrapper that stacks this handler sets ``trace.output`` from
            the value it returns.
        """
        del output
        # Zero contributions (including every let) must not widen a run
        # to the ambient default. Subsequent scores promote in trace order.
        # A total of none is a number of the run's own precision.
        if self._score_dtype is None:
            self._score_dtype = (
                run.contributions[0].weight.dtype
                if run.contributions
                else run.literal_dtype
            )
        events = self._recorder.events
        draws = [event for event in events if event.operation == RANDOM_SAMPLE]
        recorded = [self._record_site(run, event) for event in draws]
        drawn, stacked = self._stack_occurrences(run, draws, recorded)
        for score in self._program_scores(run):
            drawn.append(score)
            self._run_axes[score.name] = False
        named = iter(zip(drawn, _occurrences(drawn), strict=True))
        sites: dict[str, SampleSite] = {}
        # The joint adds site densities in trace order. Keep each host
        # score at its recorded position relative to the draws; a stacked
        # site takes the position of its first occurrence.
        steps = SiteOccurrences()
        pending: dict[str, list[tuple[tuple[int, ...], SampleSite]]] = {}
        for position, event in enumerate(events):
            if event.operation != RANDOM_SAMPLE:
                self._record_step(run, event, sites, steps, pending)
            elif position in stacked:
                site = stacked[position]
                sites[site.name] = site
            elif not event.iterations:
                original, site = next(named)
                self._run_axes[site.name] = self._run_axes[original.name]
                sites[site.name] = site
        for original, site in named:
            self._run_axes[site.name] = self._run_axes[original.name]
            sites[site.name] = site
        for name, group in pending.items():
            first = group[0][1]
            if sites[name] is not first:
                continue
            sites[name] = SampleSite(
                name=name,
                morphism=None,
                value=stacked_occurrences(
                    name,
                    [index for index, _ in group],
                    [site.value for _, site in group],
                    self._run_axes[name],
                ),
                log_prob=sum(
                    (site.log_prob for _, site in group[1:]), start=first.log_prob
                ),
                is_deterministic=True,
                address=first.address,
                units=tuple(item for _, site in group for item in site.units),
            )
        self._run_sites.append(sites)
        if run.run_index == run.runs - 1:
            self._merge_runs()

    def _stack_occurrences(
        self,
        run: RunContext,
        draws: list[TraceEvent],
        recorded: list[SampleSite],
    ) -> tuple[list[SampleSite], dict[int, SampleSite]]:
        """Stack the occurrences of each site performed in a traversal or loop.

        A site performed inside traversals or loops is one site whose value
        stacks its occurrences, one axis per enclosing traversal or loop
        (see `SiteOccurrences`), after the run axis when the site's value
        leads with one; its density is the sum of every occurrence's.

        Parameters
        ----------
        run : RunContext
            The run, with every contribution the accumulator received.
        draws : list[TraceEvent]
            The run's sample events, in order.
        recorded : list[SampleSite]
            The site each event records, in the same order.

        Returns
        -------
        tuple[list[SampleSite], dict[int, SampleSite]]
            The sites performed outside every traversal and loop, in
            order, and each stacked site keyed by the position, among all
            the run's events, of its first occurrence.

        Raises
        ------
        ValueError
            If a stacked site's occurrences do not fill a rectangular
            layout, as when an inner loop's trip count differs between
            iterations of an outer one.
        """
        occurrences = SiteOccurrences()
        plain: list[SampleSite] = []
        groups: dict[str, list[tuple[tuple[int, ...], TraceEvent, SampleSite]]] = {}
        for event, site in zip(draws, recorded, strict=True):
            if not event.iterations:
                plain.append(site)
                continue
            index = occurrences.at(site.name, event.iterations, "trace")
            assert isinstance(index, tuple)
            groups.setdefault(site.name, []).append((index, event, site))
        first_position = {
            id(event): position for position, event in enumerate(self._recorder.events)
        }
        stacked: dict[int, SampleSite] = {}
        for name, group in groups.items():
            sites = [site for _, _, site in group]
            first = sites[0]
            if self._retain_occurrences:
                for ordinal, site in enumerate(sites):
                    address = f"{name}@{ordinal}"
                    self.trace.occurrences[address] = site.with_(name=address)
            value = stacked_occurrences(
                name,
                [index for index, _, _ in group],
                [site.value for site in sites],
                self._run_axes[name],
            )
            occurrence_axis = int(self._run_axes[name])
            occurrence_rank = len(group[0][0])
            assert isinstance(value, torch.Tensor)
            addresses = {event.address for _, event, _ in group}
            weights = [
                item.weight for item in run.contributions if item.key in addresses
            ]
            log_prob = first.log_prob if not weights else weights[0]
            for weight in weights[1:]:
                log_prob = log_prob + weight
            stacked[first_position[id(group[0][1])]] = SampleSite(
                name=name,
                morphism=first.morphism,
                value=value,
                log_prob=log_prob,
                is_observed=any(site.is_observed for site in sites),
                is_deterministic=all(site.is_deterministic for site in sites),
                sampleable=None,
                address=first.address,
                metadata=dict(first.metadata),
                occurrence_shape=tuple(
                    value.shape[occurrence_axis : occurrence_axis + occurrence_rank]
                ),
            )
        return plain, stacked

    @property
    def run_axes(self) -> dict[str, bool]:
        """Whether each site's value in one run leads with the run axis.

        Returns
        -------
        dict[str, bool]
            The flag of every site recorded, by name.
        """
        return dict(self._run_axes)

    def positional_state(self) -> list[torch.Tensor]:
        """The tensors of the trace's sites, for runs mapped over positions.

        Each site's value, density, sampleable input, tensor metadata,
        and unit environments, in site order.

        Returns
        -------
        list[torch.Tensor]
            The tensors, as `adopt_positional_state` reads them back.

        Raises
        ------
        ValueError
            If a site's value is not a tensor: a structured site is traced
            in one independent run.
        """
        layout: list[tuple[str, str, int]] = []
        tensors: list[torch.Tensor] = []
        for name, site in self.trace.sites.items():
            if not isinstance(site.value, torch.Tensor):
                raise ValueError(
                    f"structured trace site {name!r} requires one independent run"
                )
            layout.append((name, "value", 0))
            tensors.append(site.value)
            layout.append((name, "log_prob", 0))
            tensors.append(site.log_prob)
            if isinstance(site.sampleable, TorchSampleable):
                layout.append((name, "input", 0))
                tensors.append(site.sampleable.input)
            for key in sorted(site.metadata):
                held = site.metadata[key]
                if isinstance(held, torch.Tensor):
                    layout.append((name, f"metadata:{key}", 0))
                    tensors.append(held)
            for index, unit in enumerate(site.units):
                for key in sorted(unit.environment):
                    layout.append((name, f"unit:{key}", index))
                    tensors.append(unit.environment[key])
        self._positional_layout = layout
        return tensors

    def adopt_positional_state(
        self, tensors: list[torch.Tensor], positions: int
    ) -> None:
        """Lay the mapped runs' sites out along the run axis.

        As `_merge_runs` lays out runs made one by one: a value that
        leads with the run axis in one run is joined along it, any other
        gains it; each run's density is summed to one number; the
        sampleable and metadata are those of the first run; and every
        run's units are kept.

        Parameters
        ----------
        tensors : list[torch.Tensor]
            The tensors `positional_state` listed, the position axis
            leading each.
        positions : int
            The number of runs.

        Raises
        ------
        RuntimeError
            If a value classified as leading with the run axis does not.
        """
        values: dict[tuple[str, str, int], torch.Tensor] = dict(
            zip(self._positional_layout, tensors, strict=True)
        )
        for name, site in list(self.trace.sites.items()):
            value = values[(name, "value", 0)]
            if self._run_axes[name]:
                if value.dim() < 2 or int(value.shape[1]) != 1:
                    raise RuntimeError(
                        f"site {name!r} leads with the run axis but its value "
                        f"in one run has shape {tuple(value.shape[1:])}"
                    )
                value = value.reshape(positions, *value.shape[2:])
            sampleable = site.sampleable
            if isinstance(sampleable, TorchSampleable):
                sampleable = sampleable.with_(input=values[(name, "input", 0)][0])
            metadata = {
                key: values[(name, f"metadata:{key}", 0)][0]
                if isinstance(held, torch.Tensor)
                else held
                for key, held in site.metadata.items()
            }
            units = tuple(
                unit.with_(
                    environment={
                        key: values[(name, f"unit:{key}", index)][position]
                        for key in unit.environment
                    }
                )
                for position in range(positions)
                for index, unit in enumerate(site.units)
            )
            self.trace.sites[name] = site.with_(
                value=value,
                log_prob=values[(name, "log_prob", 0)].reshape(positions, -1).sum(-1),
                sampleable=sampleable,
                metadata=metadata,
                units=units,
            )
        self._run_sites = []
        self.trace.occurrences.clear()
        self._mapped_runs = positions
        self._positional_layout = []

    def _program_scores(self, run: RunContext) -> list[SampleSite]:
        """The scores the program itself added that no step accounts for.

        A program that runs as its checked computation scores an
        observation or a ``score`` statement by a ``Score.add`` of its
        own, with no host step to record it. Each such contribution is a
        deterministic site of the trace named ``"score:<path>"`` by the
        structural path of its request, so the trace's joint holds every
        contribution that reached the accumulator.

        Parameters
        ----------
        run : RunContext
            The run.

        Returns
        -------
        list[SampleSite]
            One site per contribution, in the order they arrived.
        """
        recorded = {
            ("steps", step.position, "score")
            for step in self._steps.values()
            if step.kind == "score"
        }
        scores: list[SampleSite] = []
        for item in run.contributions:
            if item.derived or tuple(item.path[:3]) in recorded:
                continue
            scores.append(
                SampleSite(
                    name="score:" + ".".join(str(part) for part in item.path),
                    morphism=None,
                    value=item.weight,
                    log_prob=item.weight,
                    is_deterministic=True,
                    address=item.key,
                )
            )
        return scores

    def _merge_runs(self) -> None:
        """Lay the recorded runs' sites out along the run axis.

        A site's one-run value that leads with the run axis (any site
        not plated, and any let or score computed from such a value) is
        concatenated along it; any other one-run value gains the run
        axis by stacking. Each run's density of a site is summed to one
        number, so the site's ``log_prob`` is ``(B,)``.

        Raises
        ------
        RuntimeError
            If a value classified as leading with the run axis does not.
        """
        runs = self._run_sites
        for name, first in runs[0].items():
            per_run = [sites[name] for sites in runs]
            if len(per_run) == 1:
                value = first.value
            elif self._run_axes[name]:
                for site in per_run:
                    if site.value.dim() == 0 or int(site.value.shape[0]) != 1:
                        raise RuntimeError(
                            f"site {name!r} leads with the run axis but its value "
                            f"in one run has shape {tuple(site.value.shape)}"
                        )
                value = torch.cat([site.value for site in per_run], dim=0)
            else:
                value = torch.stack([site.value for site in per_run], dim=0)
            log_prob = torch.stack([site.log_prob.sum() for site in per_run])
            self.trace.sites[name] = SampleSite(
                name=name,
                morphism=first.morphism,
                value=value,
                log_prob=log_prob,
                is_observed=any(site.is_observed for site in per_run),
                is_deterministic=first.is_deterministic,
                sampleable=first.sampleable,
                address=first.address,
                metadata=dict(first.metadata),
                units=tuple(item for site in per_run for item in site.units),
                occurrence_shape=first.occurrence_shape,
            )

    def _record_site(self, run: RunContext, event: TraceEvent) -> SampleSite:
        """Record one sample site from its trace event.

        Parameters
        ----------
        run : RunContext
            The run.
        event : TraceEvent
            The recorded request and answer.

        Returns
        -------
        SampleSite
            The site, named by its label.

        Raises
        ------
        ValueError
            If a structured site is traced across several independent runs.
        """
        label, drawn_from = event.arguments
        assert isinstance(label, str)
        value = event.result
        if isinstance(drawn_from, FiniteSampleable):
            if run.runs != 1:
                raise ValueError(
                    f"structured trace site {label!r} requires one independent run"
                )
            sampleable = drawn_from
            declared = None
            carries_run_axis = False
        else:
            assert isinstance(value, torch.Tensor)
            carries_run_axis = run.site_carries_run_axis(label)
            if isinstance(drawn_from, RuntimeDistribution):
                # A machine run draws one run's value, which has no run axis.
                # A site not drawn over a plate leads with the run axis in
                # a trace, as a compiled program's does.
                morphism = site_morphism(drawn_from)
                sampleable = TorchSampleable(
                    morphism=morphism,
                    input=torch.zeros(0, dtype=drawn_from.numbers.real_dtype),
                )
                if not isinstance(morphism, PlateDraw):
                    value = value.unsqueeze(0)
                    carries_run_axis = True
            else:
                assert isinstance(drawn_from, TorchSampleable)
                sampleable = drawn_from
            declared = sampleable.declared
        contributions = [
            item for item in run.contributions if item.key == event.address
        ]
        observed = any(item.role == "condition-score" for item in contributions)
        intervened = event.address in run.interventions
        if contributions:
            log_prob = contributions[0].weight
            for item in contributions[1:]:
                log_prob = log_prob + item.weight
        elif isinstance(sampleable, FiniteSampleable):
            log_prob = sampleable.numbers.zero()
        else:
            assert isinstance(value, torch.Tensor)
            log_prob = torch.zeros(
                value.shape[:1] if value.dim() > 0 else (1,),
                device=value.device,
                dtype=self._score_dtype,
            )
        self._run_axes[label] = carries_run_axis
        return SampleSite(
            name=label,
            morphism=declared,
            value=value,
            log_prob=log_prob,
            is_observed=observed,
            is_deterministic=intervened,
            sampleable=sampleable,
            address=event.address,
            metadata=dict(run.annotations.get(label, {})),
        )

    def _record_step(
        self,
        run: RunContext,
        event: TraceEvent,
        sites: dict[str, SampleSite],
        steps: SiteOccurrences,
        pending: dict[str, list[tuple[tuple[int, ...], SampleSite]]],
    ) -> None:
        """Record one let or score step from its trace event.

        A binding a loop's body makes once per iteration is one stacked
        binding, as the loop's sites are: its occurrences are gathered in
        ``pending`` and stacked once the run's events are read.

        Parameters
        ----------
        run : RunContext
            The run.
        event : TraceEvent
            The recorded request and answer.
        sites : dict[str, SampleSite]
            The run's sites, which the binding joins.
        steps : SiteOccurrences
            Where each binding made in a loop falls among its occurrences.
        pending : dict[str, list[tuple[tuple[int, ...], SampleSite]]]
            The occurrences of each binding made in a loop, by name.
        """
        step = self._steps[event.address[0]]
        assert isinstance(step.spec, Let | Score)
        name = step.spec.name
        index: tuple[int, ...] = ()
        if event.iterations:
            occurrence = steps.at(name, event.iterations, "trace")
            assert isinstance(occurrence, tuple)
            index = occurrence
        value = event.result
        if step.kind != "score" and isinstance(
            value, tuple | list | RuntimeConstructor | RuntimeInjection
        ):
            # A let binding a tuple holds a product of values, one binding a
            # list a collection of values with no tensor form (records,
            # products, text), one binding a constructor value a value of a
            # declared type, and one binding a sum element a summand's
            # element at its position, rather than one tensor; the trace records
            # tensor-valued bindings, and the components are bindings of
            # their own once a let projects them.
            return
        assert isinstance(value, torch.Tensor)
        if step.kind == "score":
            log_prob = self._step_contribution(run, step, event, value)
        else:
            log_prob = torch.zeros((), device=value.device, dtype=self._score_dtype)
        self._run_axes[name] = run.carries_run_axis(step.program, step.spec.name)
        site = SampleSite(
            name=name,
            morphism=None,
            value=value,
            log_prob=log_prob,
            is_deterministic=True,
            address=event.address,
            units=self._step_units(
                run, step, event, "".join(f"[{position}]" for position in index)
            ),
        )
        if not index:
            sites[name] = site
            return
        if name not in pending:
            # The stacked binding keeps the place of its first occurrence.
            sites[name] = site
        pending.setdefault(name, []).append((index, site))

    @staticmethod
    def _step_units(
        run: RunContext, step: HostStep, event: TraceEvent, occurrence: str
    ) -> tuple[SiteUnits, ...]:
        """The units of a score step, at the values the step read.

        Parameters
        ----------
        run : RunContext
            The run.
        step : HostStep
            The step's host part.
        event : TraceEvent
            The host part's recorded request, whose argument is the
            environment the step read.
        occurrence : str
            The index of the step's occurrence in a loop, ``"[<n>]"`` per
            level, or empty outside every loop.

        Returns
        -------
        tuple[SiteUnits, ...]
            The units, or nothing for a step that declares none.
        """
        spec = step.spec
        if not isinstance(spec, Score) or spec.units is None:
            return ()
        (argument,) = event.arguments
        assert isinstance(argument, tuple)
        environment: dict[str, torch.Tensor] = {}
        for name, value in zip(step.environment, argument, strict=True):
            assert isinstance(value, torch.Tensor)
            environment[name] = (
                value[0] if run.carries_run_axis(step.program, name) else value
            )
        factorization = spec.units
        conditions = run.conditions()
        if not conditions.unconditioned and factorization.under is not None:
            factorization = factorization.under(conditions)
        return (
            SiteUnits(
                factorization=factorization,
                environment=environment,
                occurrence=occurrence,
            ),
        )

    def _step_contribution(
        self,
        run: RunContext,
        step: HostStep,
        event: TraceEvent,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """The contribution a score step's ``Score.add`` made, as accumulated.

        Parameters
        ----------
        run : RunContext
            The run.
        step : HostStep
            The score step's host part.
        event : TraceEvent
            The host part's recorded request, whose dynamic address the
            ``Score.add`` of the same occurrence shares.
        value : torch.Tensor
            The step's value, which shapes the zero returned when the
            contribution never reached the accumulator.

        Returns
        -------
        torch.Tensor
            The contribution after every transformer on the stack.
        """
        frames = event.address[1]
        total: torch.Tensor | None = None
        for item in run.contributions:
            if tuple(item.path[:3]) == ("steps", step.position, "score") and (
                item.key[1] == frames
            ):
                total = item.weight if total is None else total + item.weight
        if total is None:
            return torch.zeros_like(value)
        return total

    def total_log_joint(self, device: torch.device) -> torch.Tensor:
        """Sum every site's density into the joint, one per run.

        Parameters
        ----------
        device : torch.device
            Device the accumulator seeds on.

        Returns
        -------
        torch.Tensor
            The joint log-density of each run, shape ``(B,)``.
        """
        runs = self._mapped_runs or len(self._run_sites)
        total = torch.zeros(runs, device=device, dtype=self._score_dtype)
        for site in self.trace.sites.values():
            total = total + site.log_prob
        return total


__all__ = ["TraceHandler"]
