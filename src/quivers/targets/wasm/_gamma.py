"""Emit log gamma and its first two derivatives from Quivers' Stirling series."""

from math import pi, log
from quivers.special._gamma import _STIRLING, _STIRLING_SHAPE, _HALF_LOG_TWO_PI


def kernel(order):
    """Shift to the asymptotic range, differentiating each recurrence term."""
    z = "(local.get $z)"
    v = "(local.get $v)"
    acc = "(local.get $acc)"
    r = "(local.get $r)"
    x = "(local.get $x)"
    # The kth term has degree -(2k+1) in z (zero-based k).
    coeffs = []
    for k, c in enumerate(_STIRLING):
        for i in range(order):
            c *= -(2 * k + 1 + i)
        coeffs.append(c)
    poly = f"(f64.const {coeffs[-1]})"
    for c in reversed(coeffs[:-1]):
        poly = f"(f64.add (f64.const {c}) (f64.mul (f64.mul {r} {r}) {poly}))"
    for _ in range(order + 1):
        poly = f"(f64.mul {r} {poly})"
    if order == 0:
        base = f"(f64.add (f64.sub (f64.mul (f64.sub {z} (f64.const 0.5)) (call $log {z})) {z}) (f64.const {_HALF_LOG_TWO_PI}))"
        step = f"(call $log {z})"
        reflect = f"(f64.sub (f64.sub (f64.const {log(pi)}) (call $log (f64.abs (call $sin {r})))) {v})"
        pole = "(f64.const inf)"
    elif order == 1:
        base = f"(f64.sub (call $log {z}) (f64.mul (f64.const 0.5) {r}))"
        step = f"(f64.div (f64.const 1) {z})"
        reflect = f"(f64.sub {v} (f64.div (f64.const {pi}) (call $tan {r})))"
        pole = f"(if (result f64) (f64.eq {x} (f64.const 0)) (then (f64.div (f64.const -1) {x})) (else (f64.const nan)))"
    else:
        base = f"(f64.add {r} (f64.mul (f64.const 0.5) (f64.mul {r} {r})))"
        step = f"(f64.div (f64.const -1) (f64.mul {z} {z}))"
        reflect = f"(f64.sub (f64.div (f64.const {pi * pi}) (f64.mul (call $sin {r}) (call $sin {r}))) {v})"
        pole = "(f64.const inf)"
    return f"""
    (func $gamma{order} (param $x f64) (result f64)
      (local $z f64) (local $r f64) (local $v f64) (local $acc f64)
      (if (f64.ne {x} {x}) (then (return {x})))
      (if (f64.eq {x} (f64.const inf)) (then (return (f64.const {"0" if order == 2 else "inf"}))))
      (if (f64.le {x} (f64.const 0))
        (then
           (if (f64.eq {x} (f64.trunc {x})) (then (return {pole})))
           (local.set $z (f64.sub (f64.const 1) {x})))
        (else (local.set $z {x})))
      (block $done (loop $shift
        (br_if $done (f64.ge {z} (f64.const {_STIRLING_SHAPE})))
        (local.set $acc (f64.sub {acc} {step}))
        (local.set $z (f64.add {z} (f64.const 1))) (br $shift)))
      (local.set $r (f64.div (f64.const 1) {z}))
      (local.set $v (f64.add (f64.add {acc} {base}) {poly}))
      (if (f64.lt {x} (f64.const 0)) (then
        (local.set $r (f64.mul (f64.const {pi}) (f64.sub {x} (f64.nearest {x}))))
        (return {reflect})))
      {v})"""
