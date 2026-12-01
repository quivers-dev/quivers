"""QVR sources shared by the theory-layer tests."""

from __future__ import annotations

CARRIER = """\
theory Carrier
  sorts S
"""

MONOID = (
    CARRIER
    + """
theory Monoid[C : Carrier]
  operations
    unit : -> S
    mul : S, S -> S
  equations
    left_unit : mul(unit, x) = x
    right_unit : mul(x, unit) = x
    assoc : mul(mul(x, y), z) = mul(x, mul(y, z))
"""
)

SEMIRING = (
    MONOID
    + """
theory Additive = Monoid renaming (unit => zero, mul => plus)
theory Multiplicative = Monoid renaming (unit => one, mul => times)

theory Semiring
  include Additive + Multiplicative over Carrier
  equations
    plus_comm : plus(x, y) = plus(y, x)
    left_distrib : times(x, plus(y, z)) = plus(times(x, y), times(x, z))
    right_distrib : times(plus(x, y), z) = plus(times(x, z), times(y, z))
    left_zero : times(zero, x) = zero
    right_zero : times(x, zero) = zero
"""
)

BOOLEAN_COMPUTATIONS = """
define bool_false() : Bool !{} =
    return false

define bool_true() : Bool !{} =
    return true

define bool_or(a : Bool, b : Bool) : Bool !{} =
    return a || b

define bool_and(a : Bool, b : Bool) : Bool !{} =
    return a && b
"""

BOOLEANS = (
    SEMIRING
    + BOOLEAN_COMPUTATIONS
    + """
model Booleans of Semiring
  S = Bool
  zero = bool_false
  plus = bool_or
  one = bool_true
  times = bool_and
"""
)

LEFT_ZERO = """
family Three : Type
    constructor E : Three
    constructor A : Three
    constructor B : Three

define e3() : Three !{} =
    return (E() : Three)

define left_zero(x : Three, y : Three) : Three !{} =
    case x motive => Three
        E =>
            return y
        A =>
            return (A() : Three)
        B =>
            return (B() : Three)

model LeftZero of Monoid
  S = Three
  unit = e3
  mul = left_zero
"""
"""A three-element monoid that is not commutative: ``a * b = a``."""
