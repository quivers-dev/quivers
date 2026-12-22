"""Random draws whose base measure depends on earlier sample values."""

from math import prod
from sys import float_info
from quivers.qiec._tensor_plan import TensorCompileError, _Expr, build_plan
from quivers.qiec._tensor_records import flatten_inputs
from quivers.qiec import terms as t
from quivers.qiec.types import IndexLiteral, REAL
from quivers.qiec.kinds import NAT
from quivers.qiec.tensor_kernels import tensor
from quivers.qiec._tensor_verify import _broadcast
from quivers.qiec.families import FAMILIES
from quivers.qiec.loops import _value_type
from quivers.qiec.numbers import static_shape, number_kind
from quivers.targets._laws import LOG_COORDINATES
from ._kernels import I, broadcast, loop, stride
from ._inference import gaussian, uniform, real, positive
from ._runtime import addr

SHAPE_DRAWS = LOG_COORDINATES | {
    "Dirichlet",
    "LogGamma",
    "LogitBeta",
    "StudentT",
    "HalfStudentT",
}
LOCALS = "(local $ga f64)(local $gb f64)"


def real_tensor(dims):
    return tensor(REAL, tuple(IndexLiteral(value=k, sort=NAT) for k in dims))


def log_gamma_draw():
    # Apply the shape boost of continuous.log_space.log_standard_gamma.
    # The boosted gamma uses Marsaglia and Tsang's rejection test. Count
    # every proposal against the same invocation budget as the evaluator.
    return f"""
    (func $draw_gamma (param $a f64)(param $seed i64)(param $fuel i32)
        (result f64 i64 i32)
        (local $d f64)(local $x f64)(local $v f64)(local $logv f64)
        (local.set $d (f64.add (local.get $a) (f64.const 0.6666666666666666)))
        (loop $retry
          (if (i32.eqz (local.get $fuel)) (then (return (f64.const nan) (local.get $seed) (i32.const 0))))
          (local.set $fuel (i32.sub (local.get $fuel) (i32.const 1)))
          (local.set $x {gaussian()})
          (local.set $v (f64.div (local.get $x) (f64.mul (f64.const 3) (f64.sqrt (local.get $d)))))
          (br_if $retry (f64.le (local.get $v) (f64.const -1)))
          (local.set $logv (f64.mul (f64.const 3) (call $log1p (local.get $v))))
          (br_if $retry (f64.ge (call $log {uniform()})
            (f64.add (f64.mul (f64.const 0.5) (f64.mul (local.get $x) (local.get $x)))
              (f64.mul (local.get $d) (f64.sub (local.get $logv) (call $expm1 (local.get $logv))))))))
        (f64.add (f64.add (call $log (local.get $d)) (local.get $logv))
          (f64.div (call $log {uniform()}) (local.get $a)))
        (local.get $seed) (local.get $fuel))"""


def offset(base):
    return f"(i32.add {base} {stride(I, 8)})"


def arguments(machine, d, env, dims):
    args = {}
    code = ""
    for name, v in d.arguments:
        ty = _value_type(v)
        shape = static_shape(ty) if ty is not None else None
        if (
            ty is None
            or shape is None
            or _broadcast(shape, dims) != dims
            or number_kind(ty) != "real"
        ):
            raise TensorCompileError("unsupported sample parameter")
        target = addr("regs", machine.reserve(machine.width(ty)))
        code += machine.value(v, env, target)
        args[name] = real(f"(i32.add {target} {stride(broadcast(I, dims, shape), 8)})")
    return code, args


def sample(machine, d, env, dims, dst, record=""):
    name = d.name
    code, p = arguments(machine, d, env, dims)
    machine.imports.update(("_draw_gamma", "exp", "log", "log1p", "expm1", "cos"))
    draw = "".join(
        positive(p[q.name])
        for q in FAMILIES[name].parameters
        if q.constraint == "positive"
    )

    def gamma(shape, local="ga"):
        return f"""(call $draw_gamma {shape} (local.get $seed) (local.get $fuel))
           (local.set $fuel) (local.set $seed) (local.set ${local})
           (if (f64.ne (local.get ${local}) (local.get ${local})) (then (return (i32.const 6))))"""

    a, b = "(local.get $ga)", "(local.get $gb)"

    def half(x):
        return f"(f64.mul (f64.const 0.5) {x})"

    def log(x):
        return f"(call $log {x})"

    if name == "Dirichlet":
        # Normalize the log gamma draws with the same stable kernel as attention.
        ty = real_tensor(dims)
        scores = t.Local(name="$scores", type=ty)
        roots, inputs, _, _ = flatten_inputs((scores,), scalar_reals=True)
        slot = machine.reserve(machine.width(ty))
        ptr = offset(addr("regs", slot))
        code += loop(
            "i", prod(dims), draw + gamma(p["concentration"]) + f"(f64.store {ptr} {a})"
        )
        mass = _Expr("softmax_axis", dims, (roots[scores],))
        code += machine.emit_region(
            build_plan(inputs, mass), roots, inputs, {scores: slot}, ty, dst
        )
        return code + (loop("i", prod(dims), record) if record else "")
    if name in ("Gamma", "InverseGamma", "LogGamma"):
        draw += gamma(p["concentration"])
        v = f"(f64.sub {a} {log(p['rate'])})"
        if name == "InverseGamma":
            v = f"(f64.neg {v})"
        if name != "LogGamma":
            v = f"(call $exp {v})"
    elif name in ("Beta", "LogitBeta", "FisherSnedecor"):
        if name == "FisherSnedecor":
            u, w = half(p["df1"]), half(p["df2"])
        else:
            u, w = p["concentration1"], p["concentration0"]
        draw += gamma(u) + gamma(w, "gb")
        v = f"(f64.sub {a} {b})"
        if name == "FisherSnedecor":
            v = f"(call $exp (f64.add {v} (f64.sub {log(w)} {log(u)})))"
        elif name == "Beta":
            v = f"(f64.div (f64.const 1) (f64.add (f64.const 1) (call $exp (f64.neg {v}))))"
    else:
        draw += gamma(half(p["df"]))
        if name == "Chi2":
            v = f"(f64.mul (f64.const 2) (call $exp {a}))"
        else:
            assert name in ("StudentT", "HalfStudentT")
            log_ratio = f"(f64.sub {log(half(p['df']))} {a})"
            noise = f"(f64.mul {gaussian()} (call $exp {half(log_ratio)}))"
            v = f"(f64.mul {noise} {p['scale']})"
            v = (
                f"(f64.abs {v})"
                if name == "HalfStudentT"
                else f"(f64.add {p['loc']} {v})"
            )
    # Match the open-support bounds of Torch samples after f64 rounding.
    if name in ("Gamma", "Chi2", "Beta", "FisherSnedecor"):
        v = f"(f64.max (f64.const {float_info.min}) {v})"
    if name == "Beta":
        v = f"(f64.min (f64.const {1 - float_info.epsilon}) {v})"
    return code + loop(
        "i", prod(dims), draw + f"(f64.store {offset(dst)} {v})" + record
    )
