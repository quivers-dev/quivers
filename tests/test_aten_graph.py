"""Aten graphs replay a recorded run exactly, and refuse what they cannot replay.

Every comparison with the function itself is exact (``torch.equal``): a
graph replays the same aten calls on the same operands in the same order,
so a tolerance would hide a wrong replay.

Cover:

1. Values and gradients equal the function's at new inputs; calls reading
   no input are folded and not replayed.
2. Guards: a branch on data, a support check that raises, and a numeric
   read each send an input taking another path to the caller.
3. Held tensors: an in-place update of a datum makes the graph stale and
   `AtenGraphs` records again; a tensor that requires a gradient is read
   at every call, so an optimizer's update is seen.
4. Random draws are replayed from the generator, drawing what the
   function draws.
5. Refusals: an in-place update of an input or a datum, input-dependent
   data handed to NumPy, a result that is not a tensor.
6. The potential of a compiled program evaluates its graph, not its plan,
   after the first call, and agrees with its exact path bit for bit.
7. A recording that raises or whose graph the caller refuses restores the
   generators it drew from.
8. An SVI step replays its graph after the first step, and its losses,
   gradients and updated parameters equal those of an objective that
   keeps every step interpreted, draw for draw; a subclass that replaces a
   method of the class declaring the graph state declares none.
9. The objective of a posterior mode, with or without the Jacobian, replays
   its graph and agrees with its own path bit for bit; so does a tempered
   potential at temperatures zero, between, and one; and a log density
   evaluated without a gradient replays a graph of its own, while one
   evaluated with a gradient keeps its autograd graph.
10. A run that maps a function over positions (``torch.func.vmap``) replays
    as its batched aten calls and agrees with the function bit for bit; a
    read of its data is guarded; a change of dtype or shape records another
    graph; and a run whose result needs a gradient runs the function.
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch.distributions import Normal

from quivers._aten_graph import (
    AtenGraph,
    AtenGraphs,
    GraphRefused,
    RefusedRuns,
    inherits_behaviour,
    record_graph,
    registration_epoch,
)
from quivers._traced import GraphCache
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.effects.joint_plan import JointPlan
from quivers.inference import ELBO, SVI, AutoNormalGuide, objectives
from quivers.inference.estimators import GradientEstimator, ParticleLogDensities
from quivers.inference.guides import Guide
from quivers.inference.mcmc import PotentialFn
from quivers.inference.modes import _Objective
from quivers.inference.registry import LatentRegistry
from quivers.inference.smc import TemperedPotential
from quivers.inference.trace import trace

DATA = torch.linspace(-1.0, 2.0, 7, dtype=torch.float64)


def _density_and_gradient(
    position: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A validated normal likelihood of the data at a location and log scale.

    Parameters
    ----------
    position : torch.Tensor
        ``(loc, log_scale)``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The log density and its gradient.
    """
    with torch.enable_grad():
        leaf = position.detach().clone().requires_grad_(True)
        scale = leaf[1].exp()
        prior = Normal(0.0, 1.0, validate_args=True).log_prob(leaf).sum()
        value = Normal(leaf[0], scale, validate_args=True).log_prob(DATA).sum()
        total = prior + value
        (gradient,) = torch.autograd.grad(total, leaf)
    return total.detach(), gradient


def _positions() -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    return [torch.randn(2, generator=generator, dtype=torch.float64) for _ in range(6)]


def test_replay_equals_the_function_at_new_inputs() -> None:
    start = torch.tensor([0.1, -0.2], dtype=torch.float64)
    graph, results = record_graph(_density_and_gradient, [start])
    expected = _density_and_gradient(start)
    assert torch.equal(results[0], expected[0])
    assert torch.equal(results[1], expected[1])
    for position in _positions():
        replayed = graph.run([position])
        assert replayed is not None
        exact = _density_and_gradient(position)
        assert torch.equal(replayed[0], exact[0])
        assert torch.equal(replayed[1], exact[1])


def test_calls_reading_no_input_are_folded() -> None:
    def function(position: torch.Tensor) -> tuple[torch.Tensor]:
        constant = (DATA.exp() * 3.0).log().sum()
        return (position * constant,)

    graph, _ = record_graph(function, [torch.ones(2, dtype=torch.float64)])
    assert graph.operations == 1
    position = torch.tensor([2.0, -1.0], dtype=torch.float64)
    replayed = graph.run([position])
    assert replayed is not None
    assert torch.equal(replayed[0], function(position)[0])


def test_a_branch_on_data_is_guarded() -> None:
    def function(position: torch.Tensor) -> tuple[torch.Tensor]:
        if bool(position.sum() > 0):
            return (position.exp(),)
        return (-position,)

    graph, _ = record_graph(function, [torch.ones(3)])
    assert graph.run([torch.full((3,), 2.0)]) is not None
    assert graph.run([torch.full((3,), -2.0)]) is None


def test_dynamic_index_shape_is_guarded_before_using_the_recorded_view() -> None:
    generator = torch.Generator().manual_seed(13)

    def function(mask: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor]:
        noise = torch.rand(values.shape, generator=generator)
        indices = mask.nonzero().flatten()
        return ((values + noise).index_select(0, indices),)

    mask = torch.tensor([True, False, True, False])
    values = torch.arange(4.0)
    graph, _ = record_graph(function, (mask, values))
    changed = torch.tensor([True, True, True, False])
    state = generator.get_state()
    assert graph.run((changed, values)) is None
    assert torch.equal(generator.get_state(), state)

    same_size = torch.tensor([False, True, False, True])
    actual = graph.run((same_size, values))
    final_state = generator.get_state()
    assert actual is not None
    generator.set_state(state)
    expected = function(same_size, values)
    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
    assert torch.equal(generator.get_state(), final_state)


def test_boolean_guards_can_read_different_singleton_shapes() -> None:
    def function(position: torch.Tensor) -> tuple[torch.Tensor]:
        first = bool(position[:1] > 0)
        second = bool(position[1] > 0)
        third = bool(position[2:].unsqueeze(0) > 0)
        offset = int(first) + 2 * int(second) + 4 * int(third)
        return (position + offset,)

    graph, _ = record_graph(function, [torch.tensor([1.0, -1.0, 1.0])])
    same = torch.tensor([2.0, -2.0, 2.0])
    replayed = graph.run([same])
    assert replayed is not None and torch.equal(replayed[0], function(same)[0])
    for changed in ([-2.0, -2.0, 2.0], [2.0, 2.0, 2.0], [2.0, -2.0, -2.0]):
        assert graph.run([torch.tensor(changed)]) is None


def test_a_numeric_read_is_guarded() -> None:
    def function(position: torch.Tensor) -> tuple[torch.Tensor]:
        count = int(position.round().sum().item())
        return (position * count,)

    graph, _ = record_graph(function, [torch.tensor([1.0, 2.0])])
    same = graph.run([torch.tensor([1.2, 1.9])])
    assert same is not None and torch.equal(same[0], torch.tensor([1.2, 1.9]) * 3)
    assert graph.run([torch.tensor([5.0, 2.0])]) is None


def test_a_support_check_that_would_raise_is_guarded() -> None:
    def function(scale: torch.Tensor) -> tuple[torch.Tensor]:
        return (Normal(0.0, scale, validate_args=True).log_prob(DATA).sum(),)

    graph, _ = record_graph(function, [torch.tensor(1.0, dtype=torch.float64)])
    assert graph.run([torch.tensor(2.0, dtype=torch.float64)]) is not None
    assert graph.run([torch.tensor(0.0, dtype=torch.float64)]) is None
    with pytest.raises(ValueError):
        function(torch.tensor(0.0, dtype=torch.float64))


def test_an_updated_datum_makes_the_graph_stale_and_is_recorded_again() -> None:
    datum = torch.arange(4.0)

    def function(position: torch.Tensor) -> tuple[torch.Tensor]:
        return (position * datum.sum(),)

    graphs = AtenGraphs()
    first = graphs.run("key", function, [torch.ones(4)])
    assert first is not None and torch.equal(first[0], torch.full((4,), 6.0))
    datum.add_(1.0)
    again = graphs.run("key", function, [torch.ones(4)])
    assert again is not None and torch.equal(again[0], torch.full((4,), 10.0))
    entry = graphs.entry("key")
    assert entry is not None and not isinstance(entry, str) and not entry.stale


def test_a_parameter_is_read_at_every_call() -> None:
    weight = torch.ones(3, requires_grad=True)

    def function(position: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            loss = (weight * position).square().sum()
            (gradient,) = torch.autograd.grad(loss, weight)
        return loss.detach(), gradient

    graph, _ = record_graph(function, [torch.ones(3)])
    with torch.no_grad():
        weight.mul_(2.0)
    replayed = graph.run([torch.ones(3)])
    assert replayed is not None
    exact = function(torch.ones(3))
    assert torch.equal(replayed[0], exact[0]) and replayed[0].item() == 12.0
    assert torch.equal(replayed[1], exact[1])


def test_random_draws_are_replayed_from_their_generator() -> None:
    def function(location: torch.Tensor) -> tuple[torch.Tensor]:
        return (location + torch.randn(5, dtype=torch.float64),)

    location = torch.zeros(5, dtype=torch.float64)
    torch.manual_seed(3)
    graph, first = record_graph(function, [location])
    replays = [graph.run([location]) for _ in range(3)]
    torch.manual_seed(3)
    exact = [function(location) for _ in range(4)]
    assert torch.equal(first[0], exact[0][0])
    for replayed, expected in zip(replays, exact[1:], strict=True):
        assert replayed is not None and torch.equal(replayed[0], expected[0])


def test_an_in_place_update_of_an_input_is_refused() -> None:
    def function(position: torch.Tensor) -> tuple[torch.Tensor]:
        position.mul_(2.0)
        return (position,)

    position = torch.ones(2)
    with pytest.raises(GraphRefused, match="in place"):
        record_graph(function, [position])
    assert torch.equal(position, torch.ones(2))


def test_an_in_place_update_of_a_datum_is_refused() -> None:
    datum = torch.zeros(2)

    def function(position: torch.Tensor) -> tuple[torch.Tensor]:
        datum.add_(position)
        return (datum * 1.0,)

    with pytest.raises(GraphRefused, match="in place"):
        record_graph(function, [torch.ones(2)])
    assert torch.equal(datum, torch.zeros(2))


@pytest.mark.parametrize("held", [False, True])
def test_fallback_updates_an_external_view_and_draws_only_once(held: bool) -> None:
    graphs = AtenGraphs()
    datum = torch.zeros(4)
    position = torch.zeros(4)
    generator = torch.Generator().manual_seed(37)
    reference = torch.Generator().manual_seed(37)

    def function(x: torch.Tensor) -> tuple[torch.Tensor]:
        view = (datum if held else x).view(2, 2)
        noise = torch.rand(2, 2, generator=generator)
        torch.add(view, noise, out=view)
        return (view,)

    expected = torch.zeros(2, 2)
    for _ in range(2):
        expected.add_(torch.rand(2, 2, generator=reference))
        result = graphs.call("update", function, [position])
        assert torch.equal(result[0], expected)
        assert torch.equal(generator.get_state(), reference.get_state())
        assert isinstance(graphs.entry("update"), str)


def test_a_write_to_a_view_of_a_fresh_clone_stays_replayable() -> None:
    def function(x: torch.Tensor) -> tuple[torch.Tensor]:
        local = x.clone()
        local.view(2, 2)[1].add_(3)
        return (local,)

    graph, _ = record_graph(function, [torch.zeros(4)])
    replay = graph.run([torch.ones(4)])
    assert replay is not None
    assert torch.equal(replay[0], torch.tensor([1.0, 1.0, 4.0, 4.0]))


def test_dependent_data_handed_to_numpy_is_refused() -> None:
    def function(position: torch.Tensor) -> tuple[torch.Tensor]:
        doubled = position * 2.0
        return (torch.as_tensor(doubled.numpy().copy()),)

    with pytest.raises(GraphRefused, match="numpy"):
        record_graph(function, [torch.ones(2)])


def test_a_result_that_is_not_a_tensor_is_refused() -> None:
    def function(position: torch.Tensor) -> tuple[torch.Tensor, float]:
        return position * 2.0, 1.0

    with pytest.raises(GraphRefused, match="other than tensors"):
        record_graph(function, [torch.ones(2)])  # type: ignore[arg-type]


def test_a_refused_or_raising_key_leaves_the_exact_path_to_the_caller() -> None:
    graphs = AtenGraphs()

    def refused(position: torch.Tensor) -> tuple[torch.Tensor]:
        position.add_(1.0)
        return (position,)

    def raising(position: torch.Tensor) -> tuple[torch.Tensor]:
        raise ValueError(f"no value at {position}")

    assert graphs.run("refused", refused, [torch.ones(1)]) is None
    assert isinstance(graphs.entry("refused"), str)
    assert graphs.run("raising", raising, [torch.ones(1)]) is None
    assert graphs.entry("raising") is None


def test_assigning_a_parameter_advances_the_registration_epoch() -> None:
    module = torch.nn.Linear(2, 2)
    before = registration_epoch()
    module.weight = torch.nn.Parameter(torch.zeros(2, 2))
    assert registration_epoch() > before


_SOURCE = """
object Row : FinSet 12
object Column : FinSet 3

object Values : Real 1

program regression(design : Real[Fin Row, Fin Column]) : Row -> Values
    let beta : Column <- sample Normal(loc=0.0, scale=1.0)
    let sigma <- sample HalfNormal(scale=1.0)
    let mean = matmul(design, beta)
    observe y : Row <- Normal(loc=mean, scale=sigma)
    return y

export regression
"""


class _InterpretedPotential(PotentialFn):
    """A potential whose own `log_density` evaluates every position."""

    def log_density(self, z: torch.Tensor) -> torch.Tensor:
        return super().log_density(z)


def test_a_potential_replays_its_graph_and_agrees_with_its_exact_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = loads(_SOURCE).morphism
    assert isinstance(program, MonadicProgram)
    generator = torch.Generator().manual_seed(12)
    design = torch.randn(12, 3, generator=generator)
    observations = {"design": design, "y": design @ torch.ones(3)}
    x = torch.zeros(1, 1)
    recorded = trace(program, x, observations=dict[str, object](observations))
    registry = LatentRegistry.from_trace(program, recorded)
    potential = PotentialFn(program, registry, x, observations)
    exact = _InterpretedPotential(program, registry, x, observations)
    potential.value_and_grad(torch.zeros(4))
    scored: list[int] = []
    original = JointPlan.score

    def counting(self: JointPlan, *args: object, **kwargs: object) -> object:
        scored.append(1)
        return original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(JointPlan, "score", counting)
    for position in _positions():
        z = torch.cat([position.float(), position[:2].float()])
        graph_value, graph_gradient = potential.value_and_grad(z)
        assert not scored
        exact_value, exact_gradient = exact.value_and_grad(z)
        assert scored
        scored.clear()
        assert torch.equal(graph_value, exact_value)
        assert torch.equal(graph_gradient, exact_gradient)
    rejected = torch.tensor([0.0, 0.0, 0.0, -200.0])
    value, gradient = potential.value_and_grad(rejected)
    assert torch.equal(value, exact.value_and_grad(rejected)[0])
    assert torch.equal(gradient, torch.zeros(4))


def test_a_guard_miss_after_a_draw_restores_the_generator() -> None:
    def function(location: torch.Tensor) -> tuple[torch.Tensor]:
        noise = torch.randn(4, dtype=torch.float64)
        if bool(location.sum() > 0):
            return (location + noise,)
        return (location - noise,)

    positive = torch.ones(4, dtype=torch.float64)
    negative = -positive
    torch.manual_seed(5)
    graph, _ = record_graph(function, [positive])
    state = torch.get_rng_state()
    assert graph.run([negative]) is None
    assert torch.equal(torch.get_rng_state(), state)
    replayed = graph.run([positive])
    torch.set_rng_state(state)
    exact = function(positive)
    assert replayed is not None and torch.equal(replayed[0], exact[0])


def test_a_deep_copy_of_a_parameter_reads_the_parameter_at_every_call() -> None:
    weight = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))

    def function(position: torch.Tensor) -> tuple[torch.Tensor]:
        copied = copy.deepcopy(weight).requires_grad_(False)
        return (position * copied,)

    position = torch.ones(3, dtype=torch.float64)
    graph, _ = record_graph(function, [position])
    with torch.no_grad():
        weight.mul_(3.0)
    replayed = graph.run([position])
    assert replayed is not None
    assert torch.equal(replayed[0], function(position)[0])
    assert torch.equal(replayed[0], torch.full((3,), 3.0, dtype=torch.float64))


def test_an_in_place_update_through_a_view_of_an_input_is_refused() -> None:
    def function(position: torch.Tensor) -> tuple[torch.Tensor]:
        alias = position.view(2, 2)
        alias.mul_(2.0)
        return (alias.sum(0),)

    with pytest.raises(GraphRefused, match="in place"):
        record_graph(function, [torch.ones(4)])


def test_inputs_at_other_offsets_of_their_storage_are_read_where_they_sit() -> None:
    def function(position: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        head = position.clone()[:2].view(2, 1).expand(2, 3)
        shifted = torch.as_strided(position, (2,), (1,), position.storage_offset() + 1)
        return (head * 2.0).sum(0), shifted * 3.0

    rows = torch.arange(12.0, dtype=torch.float64).reshape(4, 3)
    graph, _ = record_graph(function, [rows[0]])
    for row in rows:
        replayed = graph.run([row])
        exact = function(row)
        assert replayed is not None
        assert torch.equal(replayed[0], exact[0])
        assert torch.equal(replayed[1], exact[1])


def test_a_refused_admission_restores_the_generator() -> None:
    def function(location: torch.Tensor) -> tuple[torch.Tensor]:
        return (location + torch.randn(4, dtype=torch.float64),)

    def refuse(graph: AtenGraph) -> None:
        raise GraphRefused(f"refused a graph of {graph.operations} calls")

    torch.manual_seed(9)
    state = torch.get_rng_state()
    with pytest.raises(GraphRefused):
        record_graph(function, [torch.zeros(4, dtype=torch.float64)], refuse)
    assert torch.equal(torch.get_rng_state(), state)


def test_a_raising_recording_restores_the_generator() -> None:
    def function(location: torch.Tensor) -> tuple[torch.Tensor]:
        noise = torch.randn(4, dtype=torch.float64)
        raise ValueError(f"drew {noise.shape}")

    torch.manual_seed(9)
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match="drew"):
        record_graph(function, [torch.zeros(4, dtype=torch.float64)])
    assert torch.equal(torch.get_rng_state(), state)


class _InterpretedELBO(ELBO):
    """An ELBO whose own `forward` keeps every step interpreted."""

    def forward(
        self,
        model: MonadicProgram,
        guide: Guide,
        x: torch.Tensor,
        observations: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        return super().forward(model, guide, x, observations)


def test_a_subclass_that_replaces_a_method_declares_no_graph_state() -> None:
    assert inherits_behaviour(ELBO, ELBO)
    assert not inherits_behaviour(_InterpretedELBO, ELBO)
    assert ELBO().graph_state() is not None
    assert _InterpretedELBO().graph_state() is None


def _svi(program: MonadicProgram, objective: ELBO) -> tuple[SVI, AutoNormalGuide]:
    guide = AutoNormalGuide(program, observed_names={"y"}, init_scale=0.5)
    optimizer = torch.optim.Adam(guide.parameters(), lr=0.05)
    return SVI(program, guide, optimizer, objective), guide


@pytest.mark.parametrize("prewarm_joint", [False, True])
def test_an_svi_step_replays_its_graph_and_agrees_with_its_own_path(
    monkeypatch: pytest.MonkeyPatch, prewarm_joint: bool
) -> None:
    """Match interpreted SVI through cold and prewarmed model graphs.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Counts executions of the objective's original Python path.
    prewarm_joint : bool
        Whether a model log-joint graph already exists before the first step.
    """
    program = loads(_SOURCE).morphism
    assert isinstance(program, MonadicProgram)
    generator = torch.Generator().manual_seed(12)
    design = torch.randn(12, 3, generator=generator)
    observations = {"design": design, "y": design @ torch.ones(3)}
    x = torch.zeros(1, 1)
    graphed, graphed_guide = _svi(program, ELBO())
    exact, exact_guide = _svi(program, _InterpretedELBO())
    assert graphed.optim is not None and exact.optim is not None
    if prewarm_joint:
        with torch.random.fork_rng(devices=[]):
            latent = graphed_guide.rsample(x)
            program.log_joint(x, {**latent, **observations})
    drawn: list[int] = []
    original = objectives._draw_particles

    def counting(
        model: MonadicProgram,
        guide: Guide,
        x: torch.Tensor,
        observations: dict[str, torch.Tensor],
        num_particles: int,
        estimator: GradientEstimator,
        power: float,
    ) -> ParticleLogDensities:
        drawn.append(1)
        return original(model, guide, x, observations, num_particles, estimator, power)

    monkeypatch.setattr(objectives, "_draw_particles", counting)
    for step in range(6):
        torch.manual_seed(step)
        graph_loss = graphed.step(x, observations)
        assert len(drawn) == (1 if step == 0 else 0)
        replayed_state = torch.get_rng_state()
        torch.manual_seed(step)
        exact_loss = exact.step(x, observations)
        assert torch.equal(replayed_state, torch.get_rng_state())
        drawn.clear()
        assert graph_loss == exact_loss
        for ours, theirs in zip(
            graphed_guide.parameters(), exact_guide.parameters(), strict=True
        ):
            assert torch.equal(ours, theirs)
            assert ours.grad is not None and theirs.grad is not None
            assert torch.equal(ours.grad, theirs.grad)
            assert not ours.grad.is_inference()
            assert not ours.grad.requires_grad
            ours_state = graphed.optim.state[ours]
            theirs_state = exact.optim.state[theirs]
            assert ours_state.keys() == theirs_state.keys()
            for name, value in ours_state.items():
                torch.testing.assert_close(
                    value, theirs_state[name], atol=0.0, rtol=0.0
                )


def test_warm_svi_preserves_the_forward_tangent_of_a_gradient() -> None:
    """A dual observation differentiates the gradient even after graph recording."""

    class WeightedObjective(ELBO):
        def graph_state(self) -> type:
            return type(self)

        def forward(
            self,
            model: MonadicProgram,
            guide: Guide,
            x: torch.Tensor,
            observations: dict[str, torch.Tensor],
        ) -> torch.Tensor:
            return next(guide.parameters()).sum() * observations["weight"]

    program = loads(_SOURCE).morphism
    assert isinstance(program, MonadicProgram)
    svi, guide = _svi(program, WeightedObjective())
    x = torch.zeros(1, 1)
    weight = torch.tensor(2.0)
    svi.step(x, {"weight": weight})
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(weight, torch.tensor(3.0))
        svi.step(x, {"weight": dual})
        gradient = next(guide.parameters()).grad
        assert gradient is not None
        primal, tangent = torch.autograd.forward_ad.unpack_dual(gradient)
        assert torch.equal(primal, torch.full_like(primal, 2.0))
        assert tangent is not None
        assert torch.equal(tangent, torch.full_like(primal, 3.0))


def test_a_nonfinite_replayed_loss_leaves_optimizer_state_unchanged() -> None:
    """A warm SVI graph checks the scalar before writing gradients or updating."""

    class WeightedObjective(ELBO):
        calls = 0

        def graph_state(self) -> type:
            return type(self)

        def forward(
            self,
            model: MonadicProgram,
            guide: Guide,
            x: torch.Tensor,
            observations: dict[str, torch.Tensor],
        ) -> torch.Tensor:
            self.calls += 1
            return next(guide.parameters()).square().sum() * observations["weight"]

    program = loads(_SOURCE).morphism
    assert isinstance(program, MonadicProgram)
    objective = WeightedObjective()
    svi, guide = _svi(program, objective)
    assert svi.optim is not None
    parameter = next(guide.parameters())
    x = torch.zeros(1, 1)
    svi.step(x, {"weight": torch.tensor(1.0)})
    step = svi.optim.state[parameter]["step"].clone()
    with pytest.raises(ValueError, match="nonfinite variational objective"):
        svi.step(x, {"weight": torch.tensor(float("inf"))})
    assert objective.calls == 1
    assert parameter.grad is None
    assert torch.equal(svi.optim.state[parameter]["step"], step)


@pytest.mark.parametrize("jacobian", [True, False])
def test_a_mode_objective_replays_its_graph_and_agrees_with_its_own_path(
    jacobian: bool,
) -> None:
    program = loads(_SOURCE).morphism
    assert isinstance(program, MonadicProgram)
    generator = torch.Generator().manual_seed(12)
    design = torch.randn(12, 3, generator=generator, dtype=torch.float64)
    observations = {"design": design, "y": design @ torch.ones(3, dtype=torch.float64)}
    x = torch.zeros(1, 1)
    recorded = trace(program, x, observations=dict[str, object](observations))
    registry = LatentRegistry.from_trace(program, recorded)
    objective = _Objective(PotentialFn(program, registry, x, observations), jacobian)
    objective.value_and_grad(torch.zeros(4, dtype=torch.float64))
    for position in _positions():
        z = torch.cat([position, position])
        graph_value, graph_gradient = objective.value_and_grad(z)
        exact_value, exact_gradient = objective._interpreted_value_and_grad(z)
        assert torch.equal(graph_value, exact_value)
        assert torch.equal(graph_gradient, exact_gradient)
    assert any(
        isinstance(entry, AtenGraph) for entry in objective._graphs._graphs.values()
    )


class _InterpretedTemperedPotential(TemperedPotential):
    """A tempered potential whose own `log_density` evaluates every position."""

    def log_density(self, z: torch.Tensor) -> torch.Tensor:
        return super().log_density(z)


@pytest.mark.parametrize("temperature", [0.0, 0.3, 1.0])
def test_a_tempered_potential_replays_its_graph_and_agrees_with_its_own_path(
    temperature: float,
) -> None:
    program = loads(_SOURCE).morphism
    assert isinstance(program, MonadicProgram)
    generator = torch.Generator().manual_seed(12)
    design = torch.randn(12, 3, generator=generator, dtype=torch.float64)
    observations = {"design": design, "y": design @ torch.ones(3, dtype=torch.float64)}
    x = torch.zeros(1, 1)
    recorded = trace(program, x, observations=dict[str, object](observations))
    registry = LatentRegistry.from_trace(program, recorded)
    tempered = TemperedPotential(program, registry, x, observations).at_temperature(
        temperature
    )
    exact = _InterpretedTemperedPotential(
        program, registry, x, observations, temperature
    )
    assert exact.graph_state() is None
    tempered.value_and_grad(torch.zeros(4, dtype=torch.float64))
    for position in _positions():
        z = torch.cat([position, position])
        graph_value, graph_gradient = tempered.value_and_grad(z)
        exact_value, exact_gradient = exact.value_and_grad(z)
        assert torch.equal(graph_value, exact_value)
        assert torch.equal(graph_gradient, exact_gradient)
    assert any(
        isinstance(entry, AtenGraph) for entry in tempered._graphs._graphs.values()
    )


def test_a_log_density_without_a_gradient_replays_its_graph() -> None:
    program = loads(_SOURCE).morphism
    assert isinstance(program, MonadicProgram)
    generator = torch.Generator().manual_seed(12)
    design = torch.randn(12, 3, generator=generator)
    observations = {"design": design, "y": design @ torch.ones(3)}
    x = torch.zeros(1, 1)
    recorded = trace(program, x, observations=dict[str, object](observations))
    registry = LatentRegistry.from_trace(program, recorded)
    potential = PotentialFn(program, registry, x, observations)
    exact = _InterpretedPotential(program, registry, x, observations)
    positions = [torch.cat([p.float(), p[:2].float()]) for p in _positions()]
    with torch.no_grad():
        potential.log_density(torch.zeros(4))
        for z in [*positions, torch.tensor([0.0, 0.0, 0.0, -200.0])]:
            assert torch.equal(potential.log_density(z), exact.log_density(z))
    assert any(
        isinstance(entry, AtenGraph) for entry in potential._graphs._graphs.values()
    )
    with torch.enable_grad():
        leaf = positions[0].clone().requires_grad_(True)
        assert potential.log_density(leaf).requires_grad


class _Owner(torch.nn.Module):
    """An owner the refused runs' graphs are kept with."""


def _mapped(theta: torch.Tensor, rows: torch.Tensor) -> dict[str, torch.Tensor]:
    def per_row(row: torch.Tensor) -> torch.Tensor:
        return Normal(theta[0], theta[1].exp(), validate_args=False).log_prob(row)

    scores = torch.func.vmap(per_row)(rows)
    return {"scores": scores, "total": scores.sum()}


def test_a_graph_cache_replays_a_mapped_run_after_refusal() -> None:
    """A position-mapped call replays ATen operations after both recordings."""
    cache = GraphCache()
    owner = _Owner()
    rows = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)
    calls = 0

    def score(theta: torch.Tensor, values: torch.Tensor) -> dict[str, torch.Tensor]:
        """Count each execution of the Python function before replay.

        Parameters
        ----------
        theta : torch.Tensor
            The location and log scale.
        values : torch.Tensor
            The observations.

        Returns
        -------
        dict[str, torch.Tensor]
            The per-row scores and their sum.
        """
        nonlocal calls
        calls += 1
        return _mapped(theta, values)

    with torch.no_grad():
        for scale in (0.5, 1.0, 2.0):
            theta = torch.tensor([0.3 * scale, -0.2 * scale], dtype=torch.float64)
            actual = cache.call_flat(owner, "mapped", score, (theta, rows))
            expected = _mapped(theta, rows)
            assert torch.equal(actual["scores"], expected["scores"])
            assert torch.equal(actual["total"], expected["total"])
    assert isinstance(cache.entries(owner)["mapped"], str)
    assert calls == 2


def test_a_position_mapped_run_replays_and_agrees_with_its_function() -> None:
    runs = RefusedRuns[_Owner]()
    owner = _Owner()
    rows = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)
    with torch.no_grad():
        for scale in (0.5, 1.0, 2.0):
            theta = torch.tensor([0.3 * scale, -0.2 * scale], dtype=torch.float64)
            replayed = runs.call(owner, "mapped", _mapped, (theta, rows), (theta, rows))
            exact = _mapped(theta, rows)
            assert torch.equal(replayed["scores"], exact["scores"])
            assert torch.equal(replayed["total"], exact["total"])
    graphs = runs.graphs(owner)
    assert graphs is not None
    assert any(isinstance(entry, AtenGraph) for entry in graphs._graphs.values())


def test_a_data_dependent_read_in_a_mapped_run_is_guarded() -> None:
    def branching(theta: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        sign = 1.0 if bool(theta.sum() > 0) else -1.0
        return torch.func.vmap(lambda row: sign * (row * theta[0]).exp())(rows)

    runs = RefusedRuns[_Owner]()
    owner = _Owner()
    rows = torch.linspace(-1.0, 1.0, 5, dtype=torch.float64)
    positive = torch.tensor([0.5, 0.5], dtype=torch.float64)
    with torch.no_grad():
        runs.call(owner, "branch", branching, (positive, rows), (positive, rows))
        for theta in (-positive, positive * 2.0, -positive * 3.0):
            replayed = runs.call(
                owner, "branch", branching, (theta, rows), (theta, rows)
            )
            assert torch.equal(replayed, branching(theta, rows))


def test_a_dtype_or_shape_change_misses_the_cache() -> None:
    runs = RefusedRuns[_Owner]()
    owner = _Owner()
    theta = torch.tensor([0.3, -0.2], dtype=torch.float64)
    rows = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)
    with torch.no_grad():
        for given in (
            (theta, rows),
            (theta.float(), rows.float()),
            (theta, rows[:4]),
        ):
            replayed = runs.call(owner, "mapped", _mapped, given, given)
            exact = _mapped(*given)
            assert replayed["total"].dtype == exact["total"].dtype
            assert torch.equal(replayed["scores"], exact["scores"])
    graphs = runs.graphs(owner)
    assert graphs is not None
    assert sum(isinstance(entry, AtenGraph) for entry in graphs._graphs.values()) == 3


def test_a_mapped_run_that_needs_a_gradient_is_not_replayed() -> None:
    runs = RefusedRuns[_Owner]()
    owner = _Owner()
    rows = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)
    theta = torch.tensor([0.3, -0.2], dtype=torch.float64)
    with torch.no_grad():
        runs.call(owner, "mapped", _mapped, (theta, rows), (theta, rows))
    leaf = theta.clone().requires_grad_(True)
    total = runs.call(owner, "mapped", _mapped, (leaf, rows), (leaf, rows))["total"]
    (gradient,) = torch.autograd.grad(total, leaf)
    (exact,) = torch.autograd.grad(_mapped(leaf, rows)["total"], leaf)
    assert torch.equal(gradient, exact)
