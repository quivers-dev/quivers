"""Emit scalar operations at the boundary of differentiable regions."""

from quivers.qiec._tensor_plan import TensorCompileError

_RELATIONS = {"eq_real", "ne_real", "lt_real", "le_real", "ge_real"}
OPS = _RELATIONS | {
    "bool_to_int",
    "bool_to_real",
    "int_to_real",
    "real_to_int",
    "eq_bool",
    "ne_bool",
    "strict_lt_real",
    "check_index_range",
    "mul_int",
    "div_int",
    "mod_int",
    "neg_int",
    "abs_int",
    "min_int",
    "max_int",
}


def emit(op, ptrs, dst):
    def fail(test, status=21):
        return f"(if {test} (then (return (i32.const {status}))))"

    def truth(expr):
        return f"(i32.store8 {dst} {expr})"

    def integer(expr):
        return f"(i64.store {dst} {expr})"

    def nonfinite(x):
        return f"(i32.eqz (f64.lt (f64.abs {x}) (f64.const inf)))"

    a = f"(i64.load {ptrs[0]})"
    flag = f"(i32.load8_u {ptrs[0]})"
    x = f"(f64.load {ptrs[0]})"
    if op == "int_to_real":
        return f"(f64.store {dst} (f64.convert_i64_s {a}))"
    if op == "bool_to_real":
        return f"(f64.store {dst} (f64.convert_i32_u {flag}))"
    if op == "bool_to_int":
        return integer(f"(i64.extend_i32_u {flag})")
    if op == "real_to_int":
        return (
            fail(nonfinite(x))
            + fail(
                f"(i32.or (f64.lt {x} (f64.const -0x1p63)) (f64.ge {x} (f64.const 0x1p63)))"
            )
            + integer(f"(i64.trunc_f64_s {x})")
        )
    neg = f"(i64.sub (i64.const 0) {a})"
    if op == "neg_int":
        return integer(neg)
    if op == "abs_int":
        return integer(f"(select {neg} {a} (i64.lt_s {a} (i64.const 0)))")
    b = f"(i64.load {ptrs[1]})"
    y = f"(f64.load {ptrs[1]})"
    if op in _RELATIONS:
        return truth(f"(f64.{op[:2]} {x} {y})")
    if op == "strict_lt_real":
        return (
            fail(nonfinite(x))
            + fail(nonfinite(y))
            + fail(f"(f64.eq {x} {y})")
            + truth(f"(f64.lt {x} {y})")
        )
    if op in ("eq_bool", "ne_bool"):
        return truth(f"(i32.{op[:2]} {flag} (i32.load8_u {ptrs[1]}))")
    if op == "check_index_range":
        return fail(
            f"(i32.or (i64.le_s {b} (i64.const 0)) (i64.ge_u {a} {b}))", 3
        ) + integer(a)
    if op == "mul_int":
        return integer(f"(i64.mul {a} {b})")
    if op in ("div_int", "mod_int"):
        check = fail(f"(i64.eqz {b})", 4)
        if op == "mod_int":
            return check + integer(f"(i64.rem_s {a} {b})")
        return (
            check
            + fail(
                f"(i32.and (i64.eq {a} (i64.const -9223372036854775808)) (i64.eq {b} (i64.const -1)))"
            )
            + integer(f"(i64.div_s {a} {b})")
        )
    if op in ("min_int", "max_int"):
        cmp = "le_s" if op == "min_int" else "ge_s"
        return integer(f"(select {a} {b} (i64.{cmp} {a} {b}))")
    raise TensorCompileError(f"unknown discrete primitive {op}")
