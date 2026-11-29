"""Checked Normal checkpoints against independent fixed-noise recurrences."""

from fractions import Fraction as Q

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ExactCheckpointedGradient,
    JvpBoundaryError,
    JvpLimit,
    JvpUnsupported,
    RANDOM_SAMPLE,
    RuntimeConfiguration,
    RuntimeSelection,
    dumps,
    exact_checkpointed_gradient,
    exact_normal_checkpointed_gradient,
    host_value,
    loads,
    run_named,
)
from quivers.qiec.checkpointing import _NormalCheckpointEvaluator
from quivers.transpile import transpile

_START = """
instance random : Random

handler replayed for Random : Real -> Real [coverage=total, implementation=foreign]
    sample resumes 1

define advance(state : Real, rate : Real, offset : Real) : Real !{random} =
    let draw <- perform random.sample[Real](site("step"), Normal(loc=rate * state, scale=offset + state * state))
    return draw + offset
"""
_POINT = Q(1, 2), Q(1, 4), Q(3, 2)
_NOISE = Q(0), Q(1, 2), Q(-1, 4)


def _source(steps=3, *, start=_START, tail=True):
    body = []
    state = "state"
    for i in range(1, steps + 1):
        call = f"advance({state}, rate, offset)"
        if tail and i == steps:
            body.append(call)
            break
        body.append(f"let state{i} <- {call}")
        state = f"state{i}"
    else:
        body.append(f"return {state}")
    entry = "\ndefine iterate(state : Real, rate : Real, offset : Real) : Real !{random} =\n"
    reference = (
        "\ndefine native(state : Real, rate : Real, offset : Real) : Real !{} =\n"
        "    handle random with replayed in\n"
    )
    return (
        start
        + entry
        + "".join(f"    {line}\n" for line in body)
        + reference
        + "".join(f"        {line}\n" for line in body)
    )


def _compile(source):
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    names = {item.name: item for item in module.computations}
    transition = names["advance"]
    draw = transition.body.first.request
    return module, names["iterate"], transition, draw.origin.static_site


def _tape(site, noise):
    return tuple(
        ((str(site), (("call", f"advance#{i}"),), ()), z)
        for i, z in enumerate(noise, 1)
    )


def _oracle(point, noise, *, constant_scale_offset=None):
    state, rate, offset = point
    sensitivity = Q(1), Q(0), Q(0)
    draws = []
    for z in noise:
        local = rate + 2 * z * state
        slope = 1 if constant_scale_offset is not None else 1 + z
        sensitivity = (
            local * sensitivity[0],
            local * sensitivity[1] + state,
            local * sensitivity[2] + slope,
        )
        scale = offset if constant_scale_offset is None else constant_scale_offset
        draw = rate * state + (scale + state**2) * z
        draws.append(draw)
        state = draw + offset
    return state, sensitivity, draws


@pytest.mark.parametrize("tail", (False, True))
def test_exact_addressed_checkpoint_and_native_value_agree(tail):
    module, owner, transition, site = _compile(_source(tail=tail))
    value, sensitivity, draws = _oracle(_POINT, _NOISE)
    assert (value, sensitivity) == (
        Q(-120201, 65536),
        (Q(-6675, 8192), Q(-1957, 4096), Q(-10479, 2048)),
    )
    tape = _tape(site, _NOISE)
    expected = ExactCheckpointedGradient(value, sensitivity, 2, 3, 3)
    for source in module, loads(dumps(module)):
        result = exact_normal_checkpointed_gradient(
            source, owner.id, transition.id, _POINT, tape, max_work=5
        )
        assert result.sweep == expected
        assert (result.primal, result.transition, result.steps) == (
            owner.id,
            transition.id,
            len(tape),
        )
    assert result.sweep.semantics.kind == "unrolled"
    configuration = RuntimeConfiguration(
        selections=(
            RuntimeSelection(
                provider="core",
                options={
                    "handlers": {
                        "replayed": {
                            "kind": "replay",
                            "policy": "clamp-no-score",
                            "values": {
                                f"step@{i}": float(draw) for i, draw in enumerate(draws)
                            },
                        }
                    }
                },
            ),
        )
    )
    actual = run_named(
        module, "native", tuple(map(float, _POINT)), runtime=configuration
    )
    assert host_value(actual.value) == value
    keys = tuple(
        event.detail["address"]
        for event in actual.trace
        if event.event == "operation.requested"
        and event.detail["operation"] == str(RANDOM_SAMPLE)
    )
    assert keys == tuple(address for address, _ in tape)
    with pytest.raises(JvpUnsupported, match="closed scalar real"):
        exact_checkpointed_gradient(module, "advance", _POINT[0], _POINT[1:], 3)


def test_exact_nearby_differences_and_same_primal_dropped_scale_tangent():
    module, owner, transition, site = _compile(_source())
    baseline = exact_normal_checkpointed_gradient(
        module, owner.id, transition.id, _POINT, _tape(site, _NOISE)
    ).sweep
    mutant_source = _source(
        start=_START.replace("offset + state * state", "1.5 + state * state")
    )
    mutated, new_owner, new_transition, new_site = _compile(mutant_source)
    assert (new_owner.id, new_transition.id, new_site) == (
        owner.id,
        transition.id,
        site,
    )
    mutant = exact_normal_checkpointed_gradient(
        mutated, new_owner.id, new_transition.id, _POINT, _tape(new_site, _NOISE)
    ).sweep
    value, sensitivity, _ = _oracle(_POINT, _NOISE, constant_scale_offset=Q(3, 2))
    assert mutant.value == baseline.value == value
    assert mutant.gradient == sensitivity == (*baseline.gradient[:2], Q(-8187, 2048))
    for component, derivative in enumerate(baseline.gradient):
        step = Q(1, 2**150)
        lo, hi = (
            tuple(x + sign * step * (i == component) for i, x in enumerate(_POINT))
            for sign in (-1, 1)
        )
        difference = (_oracle(hi, _NOISE)[0] - _oracle(lo, _NOISE)[0]) / (2 * step)
        assert abs(difference - derivative) < Q(1, 2**280)


def test_original_noise_and_address_are_reused_on_every_midpoint_replay(monkeypatch):
    points = (1, 2, 4, 8)
    actual = []
    original = _NormalCheckpointEvaluator._dispatch

    def observe(self, request, environment, stack, search_index):
        actual.append((request.address, self.noise, bool(self.parents)))
        return original(self, request, environment, stack, search_index)

    monkeypatch.setattr(_NormalCheckpointEvaluator, "_dispatch", observe)
    for steps in points:
        module, owner, transition, site = _compile(_source(steps))
        noise = (*_NOISE[:steps], *((Q(0),) * max(0, steps - len(_NOISE))))
        tape = _tape(site, noise)
        logs = steps.bit_length() - 1
        replays = steps * logs // 2
        actual.clear()
        result = exact_normal_checkpointed_gradient(
            module, owner.id, transition.id, _POINT, tape, max_work=steps + replays
        ).sweep
        assert (result.value, result.gradient) == _oracle(_POINT, noise)[:2]
        assert (
            result.replay_steps,
            result.reverse_steps,
            result.peak_saved_states,
        ) == (replays, steps, logs + 1)
        assert list(reversed(tape)) == [(a, z) for a, z, recorded in actual if recorded]
        assert sum(not recorded for _, _, recorded in actual) == replays
        assert all((address, z) in tape for address, z, _ in actual)
    actual.clear()
    with pytest.raises(JvpLimit, match="transition limit"):
        exact_normal_checkpointed_gradient(
            module, owner.id, transition.id, _POINT, tape, max_work=steps - 1
        )
    assert not actual
    with pytest.raises(JvpLimit, match="transition limit"):
        exact_normal_checkpointed_gradient(
            module, owner.id, transition.id, _POINT, tape, max_work=steps + replays - 1
        )
    assert len(actual) == steps + replays - 1


def test_uneven_checkpoint_reuses_distinct_input_tape_under_the_exact_budget(
    monkeypatch,
):
    steps = 7
    module, owner, transition, site = _compile(_source(steps, tail=False))
    noise = tuple(Q(index - 4, 16) for index in range(steps))
    tape = _tape(site, noise)
    actual = []
    original = _NormalCheckpointEvaluator._dispatch

    def observe(self, request, environment, stack, search_index):
        actual.append((request.address, self.noise, bool(self.parents)))
        return original(self, request, environment, stack, search_index)

    monkeypatch.setattr(_NormalCheckpointEvaluator, "_dispatch", observe)

    # Split [0,7) at 3, reverse [3,7), then reverse [0,3).
    schedule = (
        (0, False),
        (1, False),
        (2, False),
        (3, False),
        (4, False),
        (5, False),
        (6, True),
        (5, True),
        (3, False),
        (4, True),
        (3, True),
        (0, False),
        (1, False),
        (2, True),
        (1, True),
        (0, True),
    )
    expected = [(*tape[index], recorded) for index, recorded in schedule]
    replays = sum(index.bit_count() for index in range(steps))
    max_work = steps + replays
    assert (replays, max_work, len(expected)) == (9, 16, 16)

    value, gradient, _ = _oracle(_POINT, noise)
    result = exact_normal_checkpointed_gradient(
        module, owner.id, transition.id, _POINT, tape, max_work=max_work
    ).sweep
    assert result == ExactCheckpointedGradient(value, gradient, replays, steps, 4)
    assert actual == expected

    actual.clear()
    with pytest.raises(JvpLimit, match="checkpointed gradient transition limit"):
        exact_normal_checkpointed_gradient(
            module, owner.id, transition.id, _POINT, tape, max_work=max_work - 1
        )
    assert actual == expected[:-1]


def test_invalid_scale_boundary_and_stale_replay_keys_refuse():
    module, owner, transition, site = _compile(_source())
    tape = _tape(site, _NOISE)
    with pytest.raises(ValueError, match="checked chain length"):
        exact_normal_checkpointed_gradient(
            module, owner.id, transition.id, _POINT, tape[:-1]
        )
    with pytest.raises(JvpUnsupported, match="address differs"):
        exact_normal_checkpointed_gradient(
            module, owner.id, transition.id, _POINT, (*tape[1:], tape[0])
        )
    with pytest.raises(ValueError, match="integers or Fractions"):
        exact_normal_checkpointed_gradient(
            module, owner.id, transition.id, _POINT, ((tape[0][0], 0.0), *tape[1:])
        )
    with pytest.raises(JvpUnsupported, match="strictly positive scale"):
        exact_normal_checkpointed_gradient(
            module, owner.id, transition.id, (*_POINT[:2], Q(-1, 4)), tape
        )
    with pytest.raises(JvpLimit, match="steps"):
        exact_normal_checkpointed_gradient(
            module, owner.id, transition.id, _POINT, tape, fuel=1
        )

    branching = _START.replace(
        "return draw + offset",
        """if draw > 0.0 then
        return draw + offset
    else
        return 0.0""",
    )
    module, owner, transition, site = _compile(_source(1, start=branching))
    tape = _tape(site, (Q(0),))
    for state, expected in (
        (Q(-1, 2), (Q(0), (Q(0),) * 3)),
        (Q(1, 2), (Q(13, 8), (Q(1, 4), Q(1, 2), Q(1)))),
    ):
        actual = exact_normal_checkpointed_gradient(
            module, owner.id, transition.id, (state, *_POINT[1:]), tape
        ).sweep
        assert (actual.value, actual.gradient) == expected
    with pytest.raises(JvpBoundaryError, match="input-dependent equality boundary"):
        exact_normal_checkpointed_gradient(
            module, owner.id, transition.id, (Q(0), *_POINT[1:]), tape
        )


@pytest.mark.parametrize(
    ("source", "diagnostic"),
    (
        (
            _source().replace(
                "advance(state1, rate, offset)", "advance(state, rate, offset)"
            ),
            "current state",
        ),
        (
            _source().replace(
                "advance(state1, rate, offset)", "advance(state1, offset, rate)"
            ),
            "unchanged parameters",
        ),
        (
            _source().replace(
                "return draw + offset",
                'let again <- perform random.sample[Real](site("second"), Normal(loc=draw, scale=offset))\n    return again',
            ),
            "local scalar control",
        ),
        (
            _source().replace(
                "Normal(loc=rate * state, scale=offset + state * state)",
                "Uniform(low=rate * state, high=offset + state * state)",
            ),
            "unplated Normal",
        ),
    ),
)
def test_nonlocal_or_ambiguous_transition_shapes_refuse(source, diagnostic):
    module, owner, transition, site = _compile(source)
    with pytest.raises(JvpUnsupported, match=diagnostic):
        exact_normal_checkpointed_gradient(
            module, owner.id, transition.id, _POINT, _tape(site, _NOISE)
        )


def test_a_same_type_transition_with_the_same_formula_is_not_the_authored_callee():
    alternative = _START[_START.index("define advance") :].replace(
        "define advance(", "define other("
    )
    module, owner, transition, site = _compile(_source(start=_START + alternative))
    other = next(item for item in module.computations if item.name == "other")
    assert transition.type == other.type and transition.id != other.id
    with pytest.raises(JvpUnsupported, match="must call the declared transition"):
        exact_normal_checkpointed_gradient(
            module, owner.id, other.id, _POINT, _tape(site, _NOISE)
        )


def test_actual_emitted_pyro_at_the_same_noise_matches_the_exact_reverse_gradient():
    pytest.importorskip("pyro")
    source = _source()
    module, owner, transition, site = _compile(source)
    tape = _tape(site, _NOISE)
    result = exact_normal_checkpointed_gradient(
        module, owner.id, transition.id, _POINT, tape
    )
    pending = iter(tape)
    keys = []

    def replay(request):
        expected, z = next(pending)
        assert request["address"] == expected
        keys.append(request["address"])
        _, distribution = request["arguments"]
        return distribution.loc + float(z) * distribution.scale

    namespace = {}
    exec(transpile(parse(source), target="pyro"), namespace)
    inputs = tuple(
        torch.tensor(float(n), dtype=torch.float64, requires_grad=True) for n in _POINT
    )
    instance = owner.type.effects.entries[0].instance
    actual = namespace["qiec_iterate"](
        *inputs, qiec_operations={(str(instance), str(RANDOM_SAMPLE)): replay}
    )
    gradient = tuple(t.item() for t in torch.autograd.grad(actual, inputs))
    assert (actual.item(), gradient) == (result.sweep.value, result.sweep.gradient)
    assert keys == [address for address, _ in tape]
