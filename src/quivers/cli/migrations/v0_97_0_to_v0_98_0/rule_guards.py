"""Rule guards read every matched value at its type, and may call pure computations.

A guard compares and computes `Int`, `Bool` and `String` values and the
deduction's terms with total primitives, literals, constructors, ``if``
and ``case``, names atoms and item constructors, and calls a pure
non-recursive computation, which is inlined. An inherited guard is renamed
apart with its patterns. v0.97.0 read only ``Int`` coordinates and items
over ``Int`` fields in a guard and refused every other form: a guard naming
an atom (an unbound local), any call, and an inherited guard whose variable
is spelled like an atom of the extending deduction. A released guard reads
its values as it did, and the inliner returns a guard without calls as it
is, so released source migrates unchanged, as the probes show; no name is
added. The probes state their facts as the spans themselves, so that no
constructor of several fields, whose arity another row rewrites, appears
in them.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

GUARD_OVER_INT_ITEMS = b"""import std.semiring

object Domain : FinSet 1

deduction Names[W = std.semiring.Boolean] : Domain -> Domain [start=ok]
    atoms ok, Cat, span, differ
    constructor nm : Int -> Item
    rule apart : span(I, K, Cat(A)), span(K, J, Cat(B)) |- differ(I, J) when A != B

define facts(a : Int, b : Int) : Names.WeightedItems !{} =
    return Names.weighted_cons(Names.span(Names.nm(0), Names.nm(1), Names.Cat(Names.nm(a))), true, Names.weighted_cons(Names.span(Names.nm(1), Names.nm(2), Names.Cat(Names.nm(b))), true, Names.weighted_nil))

define proved(a : Int, b : Int) : Bool !{} =
    let fs <- facts(a, b)
    let found <- Names.Certificate.search(fs, Names.differ(Names.nm(0), Names.nm(2)), 10000, 1000000)
    case found
        Names.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "the same guard over items that hold integers" =
    expect proved(a=1, b=2)
    expect not proved(a=1, b=1)
"""

INHERITED_GUARD_OVER_INT_ITEMS = b"""import std.semiring

object Domain : FinSet 1

# The guard belongs to a signature; the extending deduction only adds a String constructor.
deduction signature Distinct
    atoms Cat, span, differ
    rule apart : span(I, K, Cat(A)), span(K, J, Cat(B)) |- differ(I, J) when A != B

deduction Names[W = std.semiring.Boolean] : Domain -> Domain [start=ok]
    extends Distinct
    atoms ok
    constructor nm : Int -> Item

define facts(a : Int, b : Int) : Names.WeightedItems !{} =
    return Names.weighted_cons(Names.span(Names.nm(0), Names.nm(1), Names.Cat(Names.nm(a))), true, Names.weighted_cons(Names.span(Names.nm(1), Names.nm(2), Names.Cat(Names.nm(b))), true, Names.weighted_nil))

define proved(a : Int, b : Int) : Bool !{} =
    let fs <- facts(a, b)
    let found <- Names.Certificate.search(fs, Names.differ(Names.nm(0), Names.nm(2)), 10000, 1000000)
    case found
        Names.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "an inherited guard compares two items that hold integers" =
    expect proved(a=1, b=2)
    expect not proved(a=1, b=1)
"""

FEATURE = Feature(
    name="rule_guards",
    probes=(
        IdentityProbe(name="guard-over-int-items", source=GUARD_OVER_INT_ITEMS),
        IdentityProbe(
            name="inherited-guard-over-int-items",
            source=INHERITED_GUARD_OVER_INT_ITEMS,
        ),
    ),
)
