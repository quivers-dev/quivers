"""Closed product compilation, including strict errors and immutable histories."""

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec import ExecutionFailure
from quivers.qiec._tensor_compile import TensorCompileError
from quivers.qiec.evaluator import RuntimeRecord


SOURCE = """
family Rows : Type = Real[Fin 2, Fin 3, Fin 4]
family History : Type = {bank : Rows, valid : Bool[Fin 3], slot : Int}

define start(x : Rows, mask : Bool[Fin 3], i : Int) : History !{} =
    return {bank=x, valid=mask, slot=i}

define write(history : History, row : Real[Fin 2, Fin 1, Fin 4], active : Bool) : {updated : History, accepted : Bool} !{} =
    let slot = history.slot
    if slot >= 0 && slot < 3 then
        let bank = for b : Fin 2, i : Fin 3, j : Fin 4. select(int(i) == slot,row[b,0,j],history.bank[b,i,j])
        let valid = for i : Fin 3. (int(i) == slot && active) || (int(i) != slot && history.valid[i])
        return {updated={bank=bank,valid=valid,slot=slot+1},accepted=true}
    else
        return {updated=history,accepted=false}

define lookup(x : Real[Fin 4, Fin 2], ids : Int[Fin 2], flag : Bool) : {output : Real[Fin 2, Fin 2]} !{} =
    let y = for i : Fin 2. x[ids[i]]
    if flag then
        return {output=y}
    else
        return {output=for i : Fin 2, j : Fin 2. 0.0}

define branch(x : Real[Fin 4, Fin 2], ids : Int[Fin 2], flag : Bool) : {output : Real[Fin 2, Fin 2]} !{} =
    if flag then
        return {output=for i : Fin 2. x[ids[i]]}
    else
        return {output=for i : Fin 2, j : Fin 2. 0.0}
"""


@pytest.fixture(scope="module")
def program():
    return loads(SOURCE)


def test_record_reuse_fork_and_reverse(program):
    write = program.compile_tensor("write")
    history = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([True, False, False])
    state = program.run("start", history, mask, 1).value
    row = torch.randn(2, 1, 4, dtype=torch.float64, requires_grad=True)
    first = write(state, row, True)
    second = write(state, row * 2, False)
    assert first.field("accepted") and second.field("accepted")
    a, b = first.field("updated"), second.field("updated")
    torch.testing.assert_close(a.field("bank")[:, 1:2], row)
    torch.testing.assert_close(b.field("bank")[:, 1:2], row * 2)
    torch.testing.assert_close(b.field("valid"), mask)
    assert a.field("valid").tolist() == [True, True, False]
    assert state.field("slot") == 1
    torch.testing.assert_close(state.field("bank"), history)
    dx, dy = torch.autograd.grad(a.field("bank").sum(), (history, row))
    expected = torch.ones_like(history)
    expected[:, 1] = 0
    torch.testing.assert_close(dx, expected)
    torch.testing.assert_close(dy, torch.ones_like(row))
    full = write(a, row, True).field("updated")
    assert not write(full, row, True).field("accepted")
    assert write(state, row, False).field("accepted")


def test_invalid_metadata_and_tensors(program):
    write = program.compile_tensor("write")
    bank = torch.ones(2, 3, 4, dtype=torch.float64)
    mask = torch.ones(3, dtype=torch.bool)
    state = program.run("start", bank, mask, 0).value
    row = bank[:, :1].clone()
    write(state, row, True)
    with pytest.raises(TypeError):
        write(state, row, 1)
    with pytest.raises(TypeError):
        write(RuntimeRecord(labels=("x",), values=(bank,)), row, False)
    with pytest.raises(ValueError):
        write(state, row[:1], True)
    with pytest.raises(ValueError):
        write(state, row.float(), False)


def test_branch_is_lazy_and_arguments_are_strict(program):
    before = program.compile_tensor("lookup")
    inside = program.compile_tensor("branch")
    x = torch.randn(4, 2)
    ids = torch.tensor([4, 0])
    with pytest.raises((IndexError, RuntimeError)):
        before(x, ids, False)
    torch.testing.assert_close(inside(x, ids, False).field("output"), x.new_zeros(2, 2))
    with pytest.raises((IndexError, RuntimeError)):
        inside(x, ids, True)


def test_tensor_condition_not_used_for_branch_selection():
    program = loads("""
define f(x : Real[Fin 2]) : {y : Real[Fin 2]} !{} =
    if x[0] > 0.0 then
        return {y=x}
    else
        return {y=-x}
""")
    with pytest.raises(TensorCompileError):
        program.compile_tensor("f")


def test_signed_host_arithmetic_selects_the_machine_branch():
    p = loads("""
define step(x : Real[Fin 3], i : Int, delta : Int) : {y:Real[Fin 3], slot:Int} !{} =
    let next = i + delta
    if next < 0 then
        return {y=x, slot=next}
    else
        return {y=-x, slot=next}

define shift(x : Real[Fin 3], ids : Int[Fin 3], offset : Int) : {y:Real[Fin 3], shifted:Int[Fin 3]} !{} =
    return {y=x, shifted=for i : Fin 3. ids[i] + offset}

define folded(x : Real[Fin 3]) : {y:Real[Fin 3], slot:Int} !{} =
    return {y=x, slot=9223372036854775807 + 1}
""")
    x = torch.arange(3, dtype=torch.float64)
    limits = torch.iinfo(torch.int64)
    step = p.compile_tensor("step")
    for index, delta in [(limits.max, 1), (limits.min, -1), (0, 7)]:
        expected = p.run("step", x, index, delta, fuel=100000).value
        actual = step(x, index, delta)
        assert type(actual.field("slot")) is int
        assert actual.field("slot") == expected.field("slot").item()
        torch.testing.assert_close(actual.field("y"), expected.field("y"))
    for invalid in (limits.max + 1, limits.min - 1):
        with pytest.raises(ValueError, match="signed 64-bit"):
            step(x, invalid, 0)
    assert p.compile_tensor("folded")(x).field("slot") == limits.min
    ids = torch.tensor([limits.max, limits.min, 42])
    shifted = p.compile_tensor("shift")(x, ids, 1)
    torch.testing.assert_close(shifted.field("shifted"), ids + 1)


def test_metadata_mask_keeps_both_derivatives_and_scalar_real_dtype():
    p = loads("""
define choose(x : Real[Fin 3], y : Real[Fin 3], flag : Bool) : {chosen:Real[Fin 3], masked:Real[Fin 3], base:Real} !{} =
    let z = for i : Fin 3. select(flag,x[i],y[i])
    return {chosen=z, masked=for i : Fin 3. select(flag,x[i],0.0), base=0.1}
""")
    choose = p.compile_tensor("choose")
    for dtype in (torch.float32, torch.float64):
        x = torch.arange(3, dtype=dtype, requires_grad=True)
        y = torch.full_like(x, 3, requires_grad=True)
        for flag in (False, True):
            record = choose(x, y, flag)
            z = record.field("chosen")
            torch.testing.assert_close(z, x if flag else y)
            torch.testing.assert_close(record.field("masked"), x if flag else x * 0)
            torch.testing.assert_close(record.field("base"), x.new_tensor(0.1))
            dx, dy = torch.autograd.grad(z.sum(), (x, y))
            torch.testing.assert_close(dx, torch.full_like(x, float(flag)))
            torch.testing.assert_close(dy, torch.full_like(y, float(not flag)))


def test_out_of_range_slot_retains_zero_row_derivative():
    p = loads("""
define write(x : Real[Fin 2,Fin 3,Fin 4], row : Real[Fin 2,Fin 1,Fin 4], slot : Int) : {y:Real[Fin 2,Fin 3,Fin 4]} !{} =
    return {y=for b : Fin 2, i : Fin 3, j : Fin 4. select(int(i) == slot,row[b,0,j],x[b,i,j])}
""")
    write = p.compile_tensor("write")
    x = torch.arange(24, dtype=torch.float64).reshape(2, 3, 4)
    row = torch.ones(2, 1, 4, dtype=torch.float64, requires_grad=True)
    for slot in (-1, 3):
        expected = p.run("write", x, row, slot, fuel=100000).value.field("y")
        actual = write(x, row, slot).field("y")
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), row),
            torch.autograd.grad(expected.sum(), row),
        )


def test_compiled_metadata_round_trip_through_machine():
    p = loads("""
family State : Type = {x:Real[Fin 3], meta:{slot:Int, flag:Bool}}
define start(x : Real[Fin 3], i : Int, active : Bool) : State !{} =
    return {x=x,meta={slot=i,flag=active}}
define step(s : State) : State !{} =
    if s.meta.flag then
        return {x=s.x+s.x,meta={slot=s.meta.slot+1,flag=false}}
    else
        return {x=-s.x,meta={slot=s.meta.slot,flag=true}}
""")
    x = torch.arange(3, dtype=torch.float64, requires_grad=True)
    initial = p.compile_tensor("start")(x, 1, True)
    from_machine = p.run("step", initial, fuel=100000).value
    meta = from_machine.field("meta")
    assert meta.field("slot").dtype == torch.int64
    assert meta.field("slot").item() == 2
    assert meta.field("flag").dtype == torch.bool
    assert not meta.field("flag").item()
    result = p.compile_tensor("step")(from_machine)
    torch.testing.assert_close(result.field("x"), -2 * x)
    (dx,) = torch.autograd.grad(result.field("x").sum(), x)
    torch.testing.assert_close(dx, torch.full_like(x, -2))
    assert initial.field("meta").field("flag") is True
    assert type(initial.field("meta").field("slot")) is int

    for bad in (
        RuntimeRecord(labels=("flag", "slot"), values=(False, True)),
        RuntimeRecord(labels=("flag", "slot"), values=(0, 1)),
        RuntimeRecord(labels=("flag", "slot"), values=(True, 1 << 63)),
        RuntimeRecord(labels=("flag", "unknown"), values=(True, 1)),
    ):
        invalid = RuntimeRecord(labels=("meta", "x"), values=(bad, x))
        with pytest.raises(
            ExecutionFailure, match=r"argument 0 \(s\) does not inhabit"
        ):
            p.run("step", invalid)


def test_scalar_tensor_mask_does_not_become_a_host_decision():
    p = loads("""
define mask(x : Real[Fin 3]) : {y:Real[Fin 3]} !{} =
    let flag = not (mean(x) > 0.0)
    return {y=for i : Fin 3. select(flag,x[i],0.0)}

define slot(x : Real[Fin 3]) : {slot:Int} !{} =
    return {slot=select(mean(x) > 0.0,1,0)}
""")
    mask = p.compile_tensor("mask")
    for sign in (-1, 1):
        x = sign * torch.arange(3, dtype=torch.float64)
        expected = p.run("mask", x, fuel=100000).value.field("y")
        torch.testing.assert_close(mask(x).field("y"), expected)
    with pytest.raises(TensorCompileError, match="host integer choice"):
        p.compile_tensor("slot")


def test_record_entry_with_local_function():
    p = loads("""
family Pair : Type = {a : Real[Fin 2], b : Real[Fin 2]}
define sum_pair(p : Pair, x : Real[Fin 2]) : Real[Fin 2] !{} =
    plus(x, p.a)
where
    define plus(u : Real[Fin 2], v : Real[Fin 2]) : Real[Fin 2] !{} =
        return u + v
""")
    a = torch.randn(2, requires_grad=True)
    x = torch.randn(2, requires_grad=True)
    y = p.compile_tensor("sum_pair")({"a": a, "b": -a}, x)
    assert isinstance(y, torch.Tensor)
    torch.testing.assert_close(y, x + a)
    for grad in torch.autograd.grad(y.sum(), (a, x)):
        torch.testing.assert_close(grad, torch.ones_like(x))


def test_local_function_preserves_nested_and_singleton_labels():
    p = loads("""
family Box : Type = {rows : Real[Fin 2]}
define pair(p : Box, x : Real[Fin 2]) : {second : Box, first : Real[Fin 2]} !{} =
    let total <- plus(x, p.rows)
    return {second={rows=total}, first=p.rows}
where
    define plus(u : Real[Fin 2], v : Real[Fin 2]) : Real[Fin 2] !{} =
        return u + v
""")
    a = torch.randn(2)
    x = torch.randn(2)
    result = p.compile_tensor("pair")({"rows": a}, x)
    assert isinstance(result, RuntimeRecord)
    second = result.field("second")
    assert isinstance(second, RuntimeRecord)
    torch.testing.assert_close(result.field("first"), a)
    torch.testing.assert_close(second.field("rows"), a + x)


def test_count_discrete_metadata_before_branching():
    p = loads("""
define check(x : Real[Fin 3], valid : Bool[Fin 3], segments : Int[Fin 3], positions : Int[Fin 3], segment : Int, position : Int, active : Bool) : {y : Real[Fin 3], accepted : Bool} !{} =
    let later = sum(for i : Fin 3. select(valid[i] && segments[i] == segment && positions[i] >= position, 1, 0))
    if not active || later == 0 then
        return {y=x, accepted=true}
    else
        return {y=-x, accepted=false}

define unsafe(x : Real[Fin 3]) : {y : Real[Fin 3]} !{} =
    let n = sum(for i : Fin 3. select(x[i] > 0.0, 1, 0))
    if n == 0 then
        return {y=x}
    else
        return {y=-x}
""")
    check = p.compile_tensor("check")
    x = torch.randn(3, dtype=torch.float64, requires_grad=True)
    inputs = (
        x,
        torch.tensor([True, True, False]),
        torch.tensor([0, 1, 0]),
        torch.tensor([3, 5, 6]),
    )
    for position, active in ((3, True), (2, True), (4, True), (2, False)):
        actual = check(*inputs, 0, position, active)
        expected = p.run("check", *inputs, 0, position, active).value
        assert isinstance(actual, RuntimeRecord)
        assert isinstance(expected, RuntimeRecord)
        assert actual.field("accepted") is bool(expected.field("accepted"))
        torch.testing.assert_close(actual.field("y"), expected.field("y"))
        y = actual.field("y")
        assert isinstance(y, torch.Tensor)
        (grad,) = torch.autograd.grad(y.sum(), x)
        torch.testing.assert_close(
            grad, torch.full_like(x, 1 if actual.field("accepted") else -1)
        )
    with pytest.raises(TensorCompileError):
        p.compile_tensor("unsafe")
    with pytest.raises(TensorCompileError, match="CPU inputs"):
        check(*(item.to("meta") for item in inputs), 0, 4, True)


def test_captured_argument_used_by_only_one_local_function():
    p = loads("""
family X : Type = Real[Fin 2]
family Params : Type = {left : X, right : X}

define residual(step : X * X -> X !{}, plus : X * X -> X !{}, p : X, x : X) : X !{} =
    let y <- step(p, x)
    plus(x, y)

define layer(p : Params, x : X, mask : X) : X !{} =
    let y <- residual(headed, combine, p.left, x)
    residual(feed, combine, p.right, y)
where
    define headed(h : X, inputs : X) : X !{} =
        return h * inputs * mask
    define combine(a : X, b : X) : X !{} =
        return a + b
    define feed(ffn : X, inputs : X) : X !{} =
        return ffn * inputs
""")
    a, b, x, mask = (torch.randn(2, requires_grad=True) for _ in range(4))
    y = p.compile_tensor("layer")({"left": a, "right": b}, x, mask)
    assert isinstance(y, torch.Tensor)
    h = x + a * x * mask
    expected = h + b * h
    torch.testing.assert_close(y, expected)
    args = (a, b, x, mask)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), args), torch.autograd.grad(expected.sum(), args)
    )


def test_fused_gain_does_not_repeat_normalization(monkeypatch):
    p = loads("""
define scale(x : Real[Fin 2, Fin 3], gain : Real[Fin 3]) : {y : Real[Fin 2, Fin 3]} !{} =
    let normalized = rms_norm(x)
    return {y=for i : Fin 2. normalized[i] * gain}
""")
    scale = p.compile_tensor("scale")
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    gain = torch.randn(3, dtype=x.dtype, requires_grad=True)
    expected = torch.nn.functional.rms_norm(x, (3,), gain, 1e-6)
    rms_norm = torch.rms_norm
    calls = []

    def record(*args):
        calls.append(args)
        return rms_norm(*args)

    monkeypatch.setattr(torch, "rms_norm", record)
    y = scale(x, gain).field("y")
    assert len(calls) == 1
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), (x, gain)),
        torch.autograd.grad(expected.sum(), (x, gain)),
    )


def test_dispatched_guard_runs_once_on_either_path(monkeypatch):
    p = loads("""
define choose(x : Real[Fin 3], flags : Bool[Fin 3]) : {y : Real[Fin 3]} !{} =
    let n = sum(for i : Fin 3. select(flags[i], 1, 0))
    if n == 0 then
        return {y=x}
    else
        return {y=-x}
""")
    choose = p.compile_tensor("choose")
    x = torch.randn(3, dtype=torch.float64)
    reduce = torch.Tensor.sum
    calls = []

    def record(t, *args, **kwargs):
        calls.append(t)
        return reduce(t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "sum", record)
    for flag in (True, False):
        calls.clear()
        y = choose(x, torch.tensor([flag, False, False])).field("y")
        assert len(calls) == 1
        torch.testing.assert_close(y, -x if flag else x)


def test_nested_offsets_preserve_records_and_count_results():
    p = loads("""
family State : Type = {left : {x : Real[Fin 3], valid : Bool[Fin 3]}, bias : Int, right : {x : Real[Fin 3], scale : Real[Fin 3]}}
define choose(s : State, shift : Int) : {y : Real[Fin 3], index : Int} !{} =
    let n = sum(for i : Fin 3. select(s.left.valid[i], 1, 0))
    if n == 0 then
        return {y=s.left.x, index=s.bias}
    else
        return {y=s.right.x * s.right.scale, index=n+shift}
""")
    choose = p.compile_tensor("choose")
    x = torch.arange(3, dtype=torch.float64)
    flags = torch.tensor([False, True, True])
    left = {"x": x, "valid": flags}
    right = RuntimeRecord(labels=("scale", "x"), values=(x + 1, x - 1))
    state = {"right": right, "bias": 13, "left": left}
    output = choose(state, 7)
    assert output.field("index") == 9
    torch.testing.assert_close(output.field("y"), (x - 1) * (x + 1))
    flags.fill_(False)
    output = choose(state, 7)
    assert output.field("index") == 13
    torch.testing.assert_close(output.field("y"), x)
    malformed = RuntimeRecord(labels=right.labels, values=(x,))
    with pytest.raises(ValueError, match=r"s.right has misaligned fields"):
        choose({**state, "right": malformed}, 7)
    with pytest.raises(ValueError, match="signed 64-bit"):
        choose({**state, "bias": 2**63}, 7)
