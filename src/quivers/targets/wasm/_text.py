"""Generate bounded UTF-8 operations on length-prefixed string slots."""

from __future__ import annotations

from quivers.qiec.primitives import STRING_HASH_OFFSET, STRING_HASH_PRIME
from quivers.qiec._tensor_plan import TensorCompileError

OPS = {
    "string_hash",
    "quote_string",
    "eq_string",
    "ne_string",
    "string_compare",
    "concat",
    "int_to_string",
}


def plus(ptr, delta):
    return f"(i32.add {ptr} {delta})"


def at(ptr, i):
    return f"(i32.load8_u offset=4 {plus(ptr, i)})"


def validate(ptr, capacity):
    """Validate the length and the UTF-8 scalar range of a raw input.

    Reject overlong encodings, isolated continuations, surrogates and
    code points beyond U+10FFFF. Check length before reading any tail.
    """
    size = f"(i32.load {ptr})"
    i = "(local.get $i)"
    c = "(local.get $j)"

    def between(x, lo, hi):
        return f"(i32.le_u (i32.sub {x} (i32.const {lo})) (i32.const {hi - lo}))"

    def fail(test):
        return f"(if {test} (then (return (i32.const 20))))"

    def sequence(n, lo, hi, first_lo, first_hi):
        tests = fail(f"(i32.lt_u (i32.sub {size} {i}) (i32.const {n}))")
        for k in range(1, n):
            byte = at(ptr, plus(i, f"(i32.const {k})"))
            valid = (
                between(byte, first_lo, first_hi) if k == 1 else between(byte, 128, 191)
            )
            tests += fail(f"(i32.eqz {valid})")
        return f"""(if {between(c, lo, hi)} (then {tests}
             (local.set $i (i32.add {i} (i32.const {n}))) (br $utf8)))"""

    return f"""
        {fail(f"(i32.gt_u {size} (i32.const {capacity}))")}
        (local.set $i (i32.const 0))
        (block $valid (loop $utf8
          (br_if $valid (i32.eq {i} {size}))
          (local.set $j {at(ptr, i)})
          {sequence(1, 0, 127, 0, 0)}
          {sequence(2, 194, 223, 128, 191)}
          {sequence(3, 224, 224, 160, 191)}
          {sequence(3, 225, 236, 128, 191)}
          {sequence(3, 237, 237, 128, 159)}
          {sequence(3, 238, 239, 128, 191)}
          {sequence(4, 240, 240, 144, 191)}
          {sequence(4, 241, 243, 128, 191)}
          {sequence(4, 244, 244, 128, 143)}
          (return (i32.const 20))))"""


def literal(text, dst, capacity):
    data = text.encode("utf-8")
    if len(data) > capacity:
        raise TensorCompileError("string literal exceeds string_bytes")
    code = f"(memory.fill {dst} (i32.const 0) (i32.const {capacity + 4}))(i32.store {dst} (i32.const {len(data)}))"
    for i in range(0, len(data), 4):
        word = int.from_bytes(data[i : i + 4], "little")
        code += f"(i32.store offset={4 + i} {dst} (i32.const {word}))"
    return code


def emit(op, ptrs, dst, capacity):
    a = ptrs[0]
    size = f"(i32.load {a})"
    i = "(local.get $i)"
    if op == "quote_string":
        # UTF-8 continuation bytes cannot be a quote or a backslash.
        # Count the escapes before writing even the first byte.
        j = "(local.get $j)"
        escape = f"(i32.or (i32.eq {at(a, i)} (i32.const 34)) (i32.eq {at(a, i)} (i32.const 92)))"
        return f"""
          (local.set $i (i32.const 0))
          (local.set $j (i32.add {size} (i32.const 2)))
          (block $sized (loop $countescapes
            (br_if $sized (i32.eq {i} {size}))
            (local.set $j (i32.add {j} {escape}))
            (local.set $i (i32.add {i} (i32.const 1))) (br $countescapes)))
          (if (i32.gt_u {j} (i32.const {capacity})) (then (return (i32.const 20))))
          (memory.fill {dst} (i32.const 0) (i32.const {capacity + 4}))
          (i32.store {dst} {j})
          (i32.store8 offset=4 {dst} (i32.const 34))
          (local.set $i (i32.const 0))
          (local.set $j (i32.const 1))
          (block $quoted (loop $escape
            (br_if $quoted (i32.eq {i} {size}))
            (if {escape} (then
              (i32.store8 offset=4 {plus(dst, j)} (i32.const 92))
              (local.set $j (i32.add {j} (i32.const 1)))))
            (i32.store8 offset=4 {plus(dst, j)} {at(a, i)})
            (local.set $j (i32.add {j} (i32.const 1)))
            (local.set $i (i32.add {i} (i32.const 1))) (br $escape)))
          (i32.store8 offset=4 {plus(dst, j)} (i32.const 34))"""
    if op == "int_to_string":
        # Take the unsigned magnitude, including the signed minimum.
        value = f"(i64.load {a})"
        neg = f"(i64.lt_s {value} (i64.const 0))"
        return f"""
          (memory.fill {dst} (i32.const 0) (i32.const {capacity + 4}))
          (local.set $i (i32.const {capacity}))
          (i64.store {a} (select (i64.sub (i64.const 0) {value}) {value} (local.tee $k {neg})))
          (loop $digits
            (if (i32.eqz {i}) (then (return (i32.const 20))))
            (local.set $i (i32.sub {i} (i32.const 1)))
            (i32.store8 offset=4 {plus(dst, i)} (i32.add (i32.const 48)
              (i32.wrap_i64 (i64.rem_u {value} (i64.const 10)))))
            (i64.store {a} (i64.div_u {value} (i64.const 10)))
            (br_if $digits (i64.ne {value} (i64.const 0))))
          (if (local.get $k) (then
            (if (i32.eqz {i}) (then (return (i32.const 20))))
            (local.set $i (i32.sub {i} (i32.const 1)))
            (i32.store8 offset=4 {plus(dst, i)} (i32.const 45))))
          (i32.store {dst} (i32.sub (i32.const {capacity}) {i}))
          (memory.copy (i32.add {dst} (i32.const 4))
            (i32.add {plus(dst, i)} (i32.const 4)) (i32.load {dst}))
          (memory.fill (i32.add {plus(dst, f"(i32.load {dst})")} (i32.const 4)) (i32.const 0) {i})"""
    if op == "string_hash":
        return f"""
          (local.set $i (i32.const 0))
          (local.set $j (i32.const {STRING_HASH_OFFSET}))
          (block $endhash (loop $hash
            (br_if $endhash (i32.eq {i} {size}))
            (local.set $j (i32.mul (i32.xor (local.get $j) {at(a, i)}) (i32.const {STRING_HASH_PRIME})))
            (local.set $i (i32.add {i} (i32.const 1))) (br $hash)))
          (i64.store {dst} (i64.extend_i32_u (i32.and (local.get $j) (i32.const 2147483647))))"""
    b = ptrs[1]
    length = f"(i32.load {b})"
    if op == "concat":
        return f"""
          (local.set $i (i32.add {size} {length}))
          (if (i32.gt_u {i} (i32.const {capacity})) (then (return (i32.const 20))))
          (memory.fill {dst} (i32.const 0) (i32.const {capacity + 4}))
          (i32.store {dst} {i})
          (memory.copy (i32.add {dst} (i32.const 4)) (i32.add {a} (i32.const 4)) {size})
          (memory.copy (i32.add {plus(dst, size)} (i32.const 4)) (i32.add {b} (i32.const 4)) {length})"""
    comparison = {
        "eq_string": f"(i32.store8 {dst} (i32.eq (local.get $j) (local.get $k)))",
        "ne_string": f"(i32.store8 {dst} (i32.ne (local.get $j) (local.get $k)))",
        "string_compare": f"""(i64.store {dst} (i64.extend_i32_s (i32.sub
            (i32.gt_u (local.get $j) (local.get $k)) (i32.lt_u (local.get $j) (local.get $k)))))""",
    }[op]
    return f"""
      (local.set $i (i32.const 0))
      (block $different (loop $lex
        (local.set $j {size})(local.set $k {length})
        (br_if $different (i32.or (i32.eq {i} {size}) (i32.eq {i} {length})))
        (local.set $j {at(a, i)})(local.set $k {at(b, i)})
        (br_if $different (i32.ne (local.get $j) (local.get $k)))
        (local.set $i (i32.add {i} (i32.const 1))) (br $lex)))
      {comparison}"""
