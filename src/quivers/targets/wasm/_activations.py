"""Scalar WebAssembly implementations of the remaining QVR activation kernels."""

from math import pi, sqrt

SELU_SCALE = 1.0507009873554805
SELU_ALPHA = 1.6732632423543772


def activation(op, x, imports):
    if op == "relu6":
        return f"(f64.max (f64.const 0) (f64.min {x} (f64.const 6)))"
    if op == "softsign":
        return f"(f64.div {x} (f64.add (f64.const 1) (f64.abs {x})))"
    if op in ("elu", "selu"):
        imports.add("expm1")
        a, s = (SELU_ALPHA, SELU_SCALE) if op == "selu" else (1.0, 1.0)
        return f"""(f64.mul (f64.const {s}) (if (result f64) (f64.gt {x} (f64.const 0))
                   (then {x}) (else (f64.mul (f64.const {a}) (call $expm1 {x})))))"""
    imports.add("exp")
    if op in ("erf", "erfc", "gelu"):
        imports.add("_gauss")
        if op == "gelu":
            return f"(f64.mul (f64.mul (f64.const 0.5) {x}) (call $gauss (f64.mul (f64.const {-1 / sqrt(2)}) {x}) (i32.const 1)))"
        return f"(call $gauss {x} (i32.const {int(op == 'erfc')}))"
    if op == "silu":
        return f"(f64.div {x} (f64.add (f64.const 1) (call $exp (f64.neg {x}))))"
    imports.add("log1p")
    tail = f"(call $log1p (call $exp (f64.neg (f64.abs {x}))))"
    if op == "logsigmoid":
        return f"(f64.sub (f64.min (f64.const 0) {x}) {tail})"
    assert op == "mish"
    imports.add("tanh")
    return f"(f64.mul {x} (call $tanh (f64.add (f64.max (f64.const 0) {x}) {tail})))"


# For small magnitudes use erf(x) = 2x exp(-x²)/sqrt(pi) times
# sum_k (2x²)^k / (2k+1)!!. In the tails compute erfc directly by
# Laplace's continued fraction to avoid loss of relative precision.
GAUSS = f"""
(func $gauss (param $arg f64) (param $complement i32) (result f64)
  (local $x f64) (local $xx f64) (local $v f64) (local $k f64) (local $scale f64)
  (local.set $x (f64.abs (local.get $arg)))
  (local.set $xx (f64.mul (local.get $x) (local.get $x)))
  (local.set $scale (f64.mul (f64.const {1 / sqrt(pi)}) (call $exp (f64.neg (local.get $xx)))))
  (if (f64.lt (local.get $x) (f64.const 2))
    (then
      (local.set $v (f64.const 1))
      (local.set $k (f64.const 81))
      (loop $series
        (local.set $v (f64.add (f64.const 1)
           (f64.div (f64.mul (f64.mul (f64.const 2) (local.get $xx)) (local.get $v)) (local.get $k))))
        (br_if $series (f64.gt (local.tee $k (f64.sub (local.get $k) (f64.const 2))) (f64.const 1))))
      (local.set $v (f64.mul (local.get $arg)
          (f64.mul (f64.const 2) (f64.mul (local.get $v) (local.get $scale)))))
      (return (select (f64.sub (f64.const 1) (local.get $v)) (local.get $v) (local.get $complement)))))
  (local.set $k (f64.const 40))
  (loop $fraction
    (local.set $v (f64.div (local.get $k) (f64.add (local.get $x) (local.get $v))))
    (br_if $fraction (f64.gt (local.tee $k (f64.sub (local.get $k) (f64.const 0.5))) (f64.const 0))))
  (local.set $v (f64.div (local.get $scale) (f64.add (local.get $x) (local.get $v))))
  (if (result f64) (local.get $complement)
    (then (select (f64.sub (f64.const 2) (local.get $v)) (local.get $v) (f64.lt (local.get $arg) (f64.const 0))))
    (else (f64.copysign (f64.sub (f64.const 1) (local.get $v)) (local.get $arg)))))
"""
