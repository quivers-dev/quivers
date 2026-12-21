"""Regression checks for reusing the static part of a passive named run."""

import gc
import weakref

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec import ExecutionFailure, run_named
from quivers.qiec.execution import CoreRuntimeProvider, RuntimeConfiguration
from quivers.qiec.numbers import NumberDomain
from tests.qiec.tensor_example import SOURCE, case


@pytest.fixture(scope="module")
def program():
    return loads(
        SOURCE
        + """
family X : Type = Real[Fin 5,Fin 7]
define forward(x : X, q : Real[Fin 4,Fin 7,Fin 3], key : Real[Fin 2,Fin 7,Fin 3], val : Real[Fin 2,Fin 7,Fin 3], out : Real[Fin 4,Fin 3,Fin 7], ix : Int[Fin 4], mask : Bool[Fin 5,Fin 5], a : Real[Fin 7], b : Real[Fin 7], up : Real[Fin 7,Fin 9], down : Real[Fin 9,Fin 7]) : X !{} =
    transform[5,7,4,2,3,9](x,q,key,val,out,ix,mask,a,b,up,down)

define ratio(x : Real[Fin 3], d : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. sqrt(x[i]) / d[i]

define flip(d : Real[Fin 3], x : Real[Fin 3]) : Real[Fin 3] !{} =
    ratio(x,d)

define unused(x : Real[Fin 3], y : Real[Fin 3]) : Real[Fin 3] !{} =
    ratio(x,x)

define extra(x : Real[Fin 3]) : Real[Fin 3] !{} =
    ratio(x + x, x)
"""
    )


def test_static_calls_reuse_events_only(program):
    _, data = case(5, 7, 4, 2, 3, 9)
    first = program.run("forward", *data.values())
    data["ix"][2] = 1
    data["mask"][1] = False
    args = tuple(
        t.detach().requires_grad_(t.is_floating_point()) for t in data.values()
    )
    leaves = tuple(t for t in args if t.requires_grad)
    current = program.run("forward", *args)
    independent = program.run("forward", *args, fuel=100000)
    assert first.result.trace is current.result.trace
    assert first.result is not current.result
    assert not torch.equal(first.value, current.value)
    assert [e.to_data() for e in current.result.trace] == [
        e.to_data() for e in independent.result.trace
    ]
    torch.testing.assert_close(current.value, independent.value, rtol=0, atol=0)
    weights = torch.randn_like(current.value)
    torch.testing.assert_close(
        torch.autograd.grad(current.value, leaves, weights),
        torch.autograd.grad(independent.value, leaves, weights),
        rtol=1e-9,
        atol=1e-10,
    )


def test_argument_order_and_rejection(program):
    x = torch.full((3,), 4.0, dtype=torch.float64)
    d = torch.full_like(x, 0.5)
    program.run("flip", x, d)
    torch.testing.assert_close(program.run("flip", d, x).value, x)
    # Machine conversions still apply to inputs outside the compiled domain.
    torch.testing.assert_close(program.run("flip", d.float(), [4, 4, 4]).value, x)
    for name, args in (
        ("flip", (d, x[:1])),
        ("flip", (d,)),
        ("flip", (d, -x)),
        ("flip", (d * 0, x)),
        ("unused", (x, d[:1])),
    ):
        program.run(name, *((x, d) if name == "unused" else (d, x)))
        with pytest.raises(ExecutionFailure) as fast:
            program.run(name, *args)
        with pytest.raises(ExecutionFailure) as slow:
            program.run(name, *args, fuel=10000)
        assert str(fast.value) == str(slow.value)
    program.run("extra", x)
    torch.testing.assert_close(program.run("extra", x).value, (2 * x).sqrt() / x)


def test_live_observer_budget_and_runtime(program):
    x = torch.ones(3, dtype=torch.float64)
    d = x.clone()
    module = program.qiec
    first = run_named(module, "ratio", (x, d))
    assert run_named(module, "ratio", (x, d)).trace is first.trace
    seen = []

    def observe(event):
        seen.append(event)
        if event.event == "run.started":
            x.fill_(9)

    assert torch.equal(
        run_named(module, "ratio", (x, d), observer=observe).value, 3 * d
    )
    assert seen
    with pytest.raises(ExecutionFailure, match="steps"):
        run_named(module, "ratio", (x, d), fuel=0)
    assert not run_named(module, "ratio", (x, d), record_trace=False).trace
    custom = RuntimeConfiguration(providers=(CoreRuntimeProvider(),))
    assert run_named(module, "ratio", (x, d), runtime=custom).runtime == "core+core"
    single = run_named(module, "ratio", (x, d), numbers=NumberDomain(real="float32"))
    assert single.value.dtype == torch.float32


def test_saved_tensor_hooks_stay_on_the_machine(program):
    x = torch.ones(3, dtype=torch.float64, requires_grad=True)
    first = program.run("ratio", x, x)
    saved = []

    def pack(value):
        saved.append(value.shape)
        return value

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda v: v):
        answer = program.run("ratio", x, x)
    assert saved
    assert answer.result.trace is not first.result.trace
    torch.testing.assert_close(answer.value, first.value)


def test_entry_does_not_retain_a_graph():
    p = loads("""
define square(x : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. x[i] * x[i]
""")
    x = torch.ones(3, dtype=torch.float64, requires_grad=True)
    ref = weakref.ref(x)
    result = p.run("square", x)
    trace = result.result.trace
    del x, result
    gc.collect()
    assert ref() is None
    x = torch.full((3,), 2.0, dtype=torch.float64)
    assert p.run("square", x).result.trace is trace


def test_positional_tensor_does_not_bypass_axis_checks():
    p = loads("""
index Subject = Ann | Bo | Cy
define weigh(x : Real[Subject]) : Real[Subject] !{} =
    return x
""")
    with pytest.raises(ExecutionFailure, match="never by position"):
        p.run("weigh", torch.ones(3))


def test_repeat_preserves_result_metadata_and_arithmetic_policy(program):
    _, data = case(5, 7, 4, 2, 3, 9)
    args = tuple(data.values())
    ordinary = program.run("forward", *args, fuel=100000)
    fast = NumberDomain(fused=True)
    program.run("forward", *args, numbers=fast)
    data["mask"][2] = False
    actual = program.run("forward", *args, numbers=fast)
    standard = program.run("forward", *args)
    control = program.run("forward", *args, fuel=100000)
    assert actual.result.computation == "forward"
    assert actual.result.runtime == "core"
    assert actual.value is actual.result.value
    assert actual.result is not standard.result
    assert [e.to_data() for e in actual.result.trace] == [
        e.to_data() for e in control.result.trace
    ]
    assert actual.result.to_data()["runtime"] == ordinary.result.to_data()["runtime"]
    torch.testing.assert_close(actual.value, control.value, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(standard.value, control.value, rtol=0, atol=0)
    with pytest.raises(TypeError, match="compared by identity"):
        standard.result.rebound(computation="renamed")
    with pytest.raises(TypeError, match="compared by identity"):
        standard.result.rebound(trace=())
    # Host conversion of mismatched input dtypes must remain available.
    single = program.run(
        "forward", *args, numbers=NumberDomain(real="float32", fused=True)
    )
    assert single.value.dtype == torch.float32
    torch.testing.assert_close(
        single.value, control.value.float(), atol=1e-4, rtol=1e-4
    )


def test_repeat_checks_changed_inputs_and_seeds_the_generator(program, monkeypatch):
    import quivers.qiec.entries as entries

    seeds = []
    monkeypatch.setattr(entries, "seed_reference_rng", seeds.append)
    x = torch.ones(3, dtype=torch.float64)
    fast = NumberDomain(fused=True)
    program.run("ratio", x, x, numbers=fast)
    regular = program.run("ratio", x, x, numbers=fast)
    seeded = program.run("ratio", x, x, numbers=fast, seed=7)
    assert seeds == [7]
    torch.testing.assert_close(seeded.value, regular.value)
    for args in ((x, x, x), (x, x[1:]), (x, x * 0)):
        with pytest.raises(ExecutionFailure) as compiled:
            program.run("ratio", *args, numbers=fast)
        with pytest.raises(ExecutionFailure) as control:
            program.run("ratio", *args, numbers=fast, fuel=10000)
        assert str(compiled.value) == str(control.value)


def test_replacing_numeric_domain_discards_cached_dtype_and_device(program):
    domain = NumberDomain(fused=True)
    assert domain.real_dtype == torch.float64
    assert domain.torch_device == torch.device("cpu")
    changed = domain.with_(real="float32", device="meta")
    assert changed.real_dtype == torch.float32
    assert changed.torch_device == torch.device("meta")
    assert domain.real_dtype == torch.float64
    x = torch.ones(3, dtype=torch.float64)
    for real in ("float32", "float64", "float32"):
        run = program.run("ratio", x, x, numbers=domain.with_(real=real))
        assert run.value.dtype == getattr(torch, real)
