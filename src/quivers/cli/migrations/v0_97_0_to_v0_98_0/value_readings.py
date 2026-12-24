"""Static sizes read as values, program returns, and calls in program expressions.

Three readings are new. A static Nat binder is read as an Int value
in a body, as in return n or 2 * n + 1; a program may return any
value, as in return 0, not only a name; and a pure computation call is
read as its value inside a program's let or score expression, as in
score rating = density(location, y). v0.97.0 refused each: a binder in
value position as an unbound local, a program returning a literal as a
syntax error, and a call in a score expression as an unknown effect
instance. So no released file writes one, and the released spellings,
fixed sizes, a returned name bound by let, and a call bound by
let ... <-, keep their meaning, as the probes show.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="value_readings",
    probes=(
        IdentityProbe(
            name="fixed-sizes",
            source=b"""define count3(x : Real[Fin 3]) : Int !{} =
    return 3

define doubled_count2(x : Real[Fin 2]) : Int !{} =
    return 2 * 2 + 1

define counted() : Int !{} =
    let k <- count3([1.0, 2.0, 3.0])
    return k

define doubled() : Int !{} =
    let k <- doubled_count2([1.0, 2.0])
    return k

test "a size the operand fixes" =
    expect counted() == 3 exactly

test "a size in integer arithmetic" =
    expect doubled() == 5 exactly
""",
        ),
        IdentityProbe(
            name="program-returns-a-name",
            source=b"""object Trial : FinSet 1

program fixed(choice : Int) : Trial -> Trial
    let seen = choice + 1
    let none = 0
    return none

define drawn(choice : Int) : Int !{} =
    let x <- fixed(choice)
    return x

test "the program returns its literal" =
    expect drawn(1) == 0 exactly
""",
        ),
        IdentityProbe(
            name="program-binds-a-call",
            source=b"""import std.weights as Weights

object Trial : FinSet 1

define density(location : Real, y : Int) : Real !{} =
    return log(select(y == 0, 0.25, 0.75)) + 0.0 * location

program rated(location : Real, y : Int) : Trial -> Trial
    let d <- density(location, y)
    score rating = d
    return y

define weighed(location : Real, y : Int) : Int * LogWeight !{} =
    handle score with Weights.weigh[Int] in
        rated(location, y)

define mass(y : Int) : Real !{} =
    let run <- weighed(1.0, y)
    return exp(weight_value(run[1]))

test "the score of a computation call" [numbers=float64] =
    expect mass(1) == 0.75 within 1e-12
""",
        ),
    ),
)
