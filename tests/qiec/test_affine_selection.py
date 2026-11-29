"""Continuation loss after an authored affine exit."""

from fractions import Fraction

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ExactJvp,
    JvpBoundaryError,
    JvpLimit,
    JvpUnsupported,
    discharge_module,
    dumps,
    finite_selection_jvp,
    loads,
)
from quivers.transpile import transpile

_SOURCE = """
effect Selection
    choose : Bool -> Bool
    loss : Real -> Unit

effect Route
    enter : Bool -> Real

instance selection : Selection
instance route : Route

handler local_route for Route : Real -> Real with (state : Real) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    enter(take : Bool) resumes aff =>
        if take then
            resume(state)
        else
            return 11.0 * state

define inner_game(x : Real, enter : Bool) : Real !{selection} =
    handle route with local_route(x) in
        let inside <- perform route.enter(enter)
        let reply <- perform selection.choose(false)
        if reply then
            let write <- perform selection.loss(3.0 * inside)
            return 7.0 * inside
        else
            let write <- perform selection.loss(5.0 * inside)
            return 19.0 * inside

define game(x : Real) : Real !{selection} =
    let start <- perform selection.loss(10.0 * x)
    let enter <- perform selection.choose(true)
    let returned <- inner_game(x, enter)
    let tail <- perform selection.loss(2.0 * x)
    return returned + x
"""


def _checked(source=_SOURCE):
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    owner = next(item for item in module.computations if item.name == "game")
    spec = next(
        item
        for item in module.effects
        if item.ref == owner.type.effects.entries[0].effect
    )
    ids = {operation.name: operation.id for operation in spec.operations}
    return module, owner, ids


def _plan(module, owner, ids, x, *, direction=1, ties=False, **limits):
    return finite_selection_jvp(
        module,
        owner.id,
        (x,),
        (direction,),
        choose=ids["choose"],
        loss=ids["loss"],
        choose_first_at_ties=ties,
        **limits,
    )


_MUTANT = _SOURCE.replace("return 11.0 * state", "return 13.0 * state")


def _oracle(x):
    # Add this common writer prefix and postlude even when the local
    # continuation aborts. Only the two continuing paths write inside it.
    loss_slopes = (12, (17, 15))
    value_slopes = (12, (20, 8))
    inner = min(range(2), key=lambda bit: x * loss_slopes[1][bit])
    losses = (loss_slopes[0], loss_slopes[1][inner])
    first = max(range(2), key=lambda bit: x * losses[bit])
    slope = value_slopes[1][inner] if first else value_slopes[0]
    choices = (True, bool(inner)) if first else (False,)
    return (
        choices,
        ExactJvp(x * slope, slope),
        ExactJvp(x * losses[first], losses[first]),
    )


@pytest.mark.parametrize("x", (-2, 0, 2))
def test_authored_affine_loss_selection_agrees_through_discharge_and_wire(x):
    module, owner, ids = _checked()
    discharged = discharge_module(module)
    assert not discharged.obstacles and discharged.module != module
    choices, value, loss = _oracle(x)
    original = _plan(module, owner, ids, x, ties=x == 0)
    for artifact in (module, discharged.module, loads(dumps(module))):
        answer = _plan(artifact, owner, ids, x, ties=x == 0)
        assert answer.value == value and answer.loss == loss
        assert answer.paths == 3 and answer.ties == (2 if x == 0 else 0)
        assert answer.decisions == original.decisions
        assert tuple(item.choice for item in answer.decisions) == choices
        assert answer.decisions[0].address[1] == ()
        if x > 0:
            assert answer.decisions[1].address[1][0][0] == "call"
            assert answer.decisions[1].losses == (17 * x, 15 * x)
    with pytest.raises(JvpLimit, match="exceeds 2 complete paths"):
        _plan(module, owner, ids, x, ties=True, max_paths=2)


def test_tied_abort_tangent_is_not_the_two_sided_derivative():
    module, owner, ids = _checked()
    with pytest.raises(JvpBoundaryError, match="equal continuation losses"):
        _plan(module, owner, ids, 0, direction=0)
    center = _plan(module, owner, ids, 0, ties=True)
    step = Fraction(1, 256)
    left, right = (_plan(module, owner, ids, x) for x in (-step, step))
    assert (left.value.value / -step, right.value.value / step) == (12, 8)
    assert (left.loss.value / -step, right.loss.value / step) == (12, 15)
    assert center.value == center.loss == ExactJvp(0, 12)
    changed, revised, same_ids = _checked(_MUTANT)
    mutant = _plan(changed, revised, same_ids, 0, ties=True)
    assert (revised.id, same_ids) == (owner.id, ids)
    assert mutant.decisions == center.decisions and mutant.loss == center.loss
    assert mutant.value.value == center.value.value
    assert mutant.value.tangent == 14


def test_only_at_most_one_use_local_control_can_enter_the_selection_runtime():
    module, owner, ids = _checked(_SOURCE.replace("resumes aff", "resumes omega"))
    with pytest.raises(
        JvpUnsupported, match="at most one resumption per authored clause"
    ):
        _plan(module, owner, ids, 0, ties=True)


def test_local_handler_cannot_replace_the_selected_effect():
    declarations = _SOURCE.split("define inner_game", 1)[0]
    module, owner, ids = _checked(
        declarations
        + """
handler overwrite for Selection : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    choose(maximize : Bool) resumes 1 =>
        resume(false)
    loss(value : Real) resumes 0 =>
        return 0.0

define game(x : Real) : Real !{selection} =
    let first <- perform selection.choose(true)
    handle selection with overwrite in
        let second <- perform selection.choose(first)
        return x
"""
    )
    with pytest.raises(JvpUnsupported, match="outside the selected effect"):
        _plan(module, owner, ids, 0, ties=True)


@pytest.mark.parametrize(
    ("x", "mutant"), ((-2, False), (0, False), (2, False), (0, True))
)
def test_emitted_pyro_replay_preserves_the_writer_outside_the_affine_exit(x, mutant):
    pytest.importorskip("pyro")
    source = _MUTANT if mutant else _SOURCE
    module, owner, ids = _checked(source)
    answer = _plan(module, owner, ids, x, ties=x == 0)
    arguments = torch.tensor(float(x), dtype=torch.float64, requires_grad=True)
    namespace = {}
    exec(transpile(parse(source), target="pyro"), namespace)
    pending = iter(answer.decisions)
    writes = []
    events = []

    def choose(request):
        (maximize,) = request["arguments"]
        expected = next(pending)
        assert (request["address"], maximize) == (expected.address, expected.maximize)
        events.append("max" if maximize else "min")
        return expected.choice

    def loss(request):
        (weight,) = request["arguments"]
        writes.append((request["address"], weight))
        events.append("loss")
        return None

    instance = str(owner.type.effects.entries[0].instance)
    emitted = namespace["qiec_game"](
        arguments,
        qiec_operations={
            (instance, str(ids["choose"])): choose,
            (instance, str(ids["loss"])): loss,
        },
    )
    (signal,) = torch.autograd.grad(emitted, arguments, retain_graph=True)
    total = sum(value for _, value in writes)
    (writer,) = torch.autograd.grad(total, arguments)
    assert (emitted.item(), signal.item()) == (answer.value.value, answer.value.tangent)
    assert (total.item(), writer.item()) == (answer.loss.value, answer.loss.tangent)
    assert signal.item() == (14 if mutant else 8 if x > 0 else 12)
    assert next(pending, None) is None
    assert events == (
        ["loss", "max", "min", "loss", "loss"] if x > 0 else ["loss", "max", "loss"]
    )
    assert writes[0][0][1] == writes[-1][0][1] == ()
    if x > 0:
        assert writes[1][0][1][0][0] == "call"
    assert len({address for address, _ in writes}) == len(writes)
