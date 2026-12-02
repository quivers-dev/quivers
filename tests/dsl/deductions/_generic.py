"""One CCG core, two different extensions of it, and generic readers."""

from __future__ import annotations

EXTENSIONS = """\
object Word : FinSet 8

deduction signature CCGCore
    atoms S, NP, N, Fwd, Bwd, span
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)

deduction signature Composition
    extends CCGCore
    atoms Raised
    rule fwd_comp : span(I, K, Fwd(X, Y)), span(K, J, Fwd(Y, Z)) |- span(I, J, Fwd(X, Z))

lexicon Words for CCGCore
    atoms the, dog, barks
    "the" : Fwd(NP, N) = the
    "dog" : N = dog
    "barks" : Bwd(S, NP) = barks

deduction Small : Word -> Word [start=S]
    extends CCGCore
    lexicon Words

deduction Large : Word -> Word [start=S]
    extends Composition
    lexicon Words

deduction Axiomatic : Word -> Word [start=S, tolerance=0.001]
    extends CCGCore
"""

READER = """
define category(module D : Deduction extends CCGCore, item : D.Item) : D.Item !{} =
    case item
        D.span(i, j, category) =>
            return category
        _ =>
            return item

define reversed(module D : Deduction extends CCGCore, item : D.Item) : D.Item !{} =
    case item
        D.span(i, j, category) =>
            return D.span(j, i, category)
        _ =>
            return item

define slashes(module D : Deduction extends CCGCore, item : D.Item) : Int !{} =
    case item
        D.Fwd(result, argument) =>
            let left <- slashes(D, result)
            let right <- slashes(D, argument)
            return left + right + 1
        D.Bwd(result, argument) =>
            let left <- slashes(D, result)
            let right <- slashes(D, argument)
            return left + right + 1
        D.span(i, j, category) =>
            let inner <- slashes(D, category)
            return inner
        _ =>
            return 0

define main(n : Int) : Int !{} =
    let small <- category(Small, Small.span(0, n, Small.Fwd(Small.NP, Small.N)))
    let a <- slashes(Small, small)
    let large <- reversed(Large, Large.span(0, n, Large.Bwd(Large.Fwd(Large.S, Large.Raised), Large.NP)))
    let b <- slashes(Large, large)
    let axiomatic <- category(Axiomatic, Axiomatic.span(Axiomatic.NP, Axiomatic.S, Axiomatic.Fwd(Axiomatic.Bwd(Axiomatic.S, Axiomatic.NP), Axiomatic.NP)))
    let c <- slashes(Axiomatic, axiomatic)
    return a * 100 + b * 10 + c
"""
