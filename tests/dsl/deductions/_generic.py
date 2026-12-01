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
"""

READER = """
define width(module D : Deduction extends CCGCore, item : D.Item) : Int !{} =
    case item
        D.span(i, j, category) =>
            return j - i
        _ =>
            return 0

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
    let a <- width(Small, Small.span(0, n, Small.S))
    let b <- width(Large, Large.span(1, n, Large.NP))
    let c <- slashes(Small, Small.span(0, 2, Small.Fwd(Small.NP, Small.N)))
    let d <- slashes(Large, Large.span(0, 2, Large.Bwd(Large.Fwd(Large.S, Large.Raised), Large.NP)))
    return a * 1000 + b * 100 + c * 10 + d
"""
