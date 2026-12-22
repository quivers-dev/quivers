"""Lower the row-major finite-support scan of GibbsKernel._enumerate."""

from math import prod
from dataclasses import replace

from quivers.qiec._tensor_plan import TensorCompileError
from ._inference import real, uniform
from ._kernels import I, J, K, loop, stride
from ._layout import aligned, WIDTH
from ._runtime import addr, copy


def outputs(frame, steps):
    for leaf in frame.leaves:
        if leaf.path[0] == "position" and leaf.kind in ("integer", "truth"):
            yield (
                ("draws", *leaf.path[1:]),
                replace(leaf, shape=(steps, *leaf.shape), size=steps * leaf.size),
            )


def sweep(driver, frame, staged, args, evaluate, scratch):
    steps = driver.spec.steps
    widths = driver.supports
    if not widths:
        raise TensorCompileError("Gibbs requires Bernoulli or Categorical sites")
    code = ""
    save = ""
    cost = 0
    capacity = 0
    driver.imports.add("exp")
    for leaf in frame.leaves:
        path = leaf.path
        if path[0] != "position":
            continue
        if leaf.kind == "real":
            save += copy(staged[path], args[path], leaf.size)
            continue
        width = widths[path[1]]
        n = prod(leaf.shape)
        cost += n * width
        if steps * cost > driver.spec.fuel:
            raise TensorCompileError("Gibbs support evaluations exceed fuel")
        capacity = max(capacity, width)
        ptr = f"(i32.add {args[path]} {stride(J, WIDTH[leaf.kind])})"
        slot = f"(i32.add {addr('tmp', scratch)} {stride(K, 8)})"
        score = real(slot)
        store = (
            f"(i64.store {ptr} (i64.extend_i32_u {K}))"
            if leaf.kind == "integer"
            else f"(i32.store8 {ptr} {K})"
        )
        collect = (
            store
            + evaluate
            + f"""
            (f64.store {slot} (local.get $score))
            (local.set $peak (f64.max (local.get $peak) (local.get $score)))"""
        )
        mass = f"""
            (local.set $acc (call $exp (f64.sub {score} (local.get $peak))))
            (local.set $total (f64.add (local.get $total) (local.get $acc)))"""
        select = (
            mass
            + f"""
            (if (f64.gt (local.get $total) (local.get $u))
              (then {store} (local.set $previous {score}) (br $chosen)))"""
        )
        step = f"""
            (local.set $peak (f64.const -inf))
            {loop("k", width, collect)}
            (if (i32.eqz (f64.lt (f64.abs (local.get $peak)) (f64.const inf))) (then (return (i32.const 23))))
            (local.set $total (f64.const 0))
            {loop("k", width, mass)}
            (local.set $u (f64.mul (local.get $total) {uniform()}))
            (local.set $total (f64.const 0))
            (block $chosen {loop("k", width, select)} (return (i32.const 23)))"""
        code += loop("j", n, step)
        dst = staged[("draws", *path[1:])]
        code += copy(f"(i32.add {dst} {stride(I, leaf.size)})", args[path], leaf.size)
        save += copy(staged[path], args[path], leaf.size)
    final = f"(f64.store {staged['log_joint',]} (local.get $previous))"
    return evaluate + loop("i", steps, code) + save + final, aligned(
        scratch + 8 * capacity
    )
