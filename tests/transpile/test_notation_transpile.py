"""Quotations transpile exactly as the constructor trees they stand for.

A quotation elaborates before the checked core, so every target sees the
hand-written encoding: for each target, the module written with quotations
and the module written with constructor trees and constructor patterns (both
opening the same notation, so both carry its generated ``Show``) render to
the same text, or are refused with the same capability kinds.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

_DECLARATIONS = """\
syntax Lambda
    sorts
        Term : object
    constructors
        Lam : (x : Term).Term -> Term
        App : Term, Term -> Term

notation LambdaNotation for Lambda
    lam : "λ" x ". " M => Lam(x. M)
    app : M " " N [assoc=left] => App(M, N)
    app > lam

open notation LambdaNotation
"""

_QUOTED = """\
define weight(t : Lambda.Term) : Real !{} =
    case t
        [| λx. x |] =>
            return 1.5
        [| λx. $b |] =>
            return 2.5
        [| $f $a |] =>
            return 3.5
        _ =>
            return 0.25

define omega() : Lambda.Term !{} =
    return [| (λx. x x) (λx. x x) |]
"""

_BY_HAND = """\
define weight(t : Lambda.Term) : Real !{} =
    case t
        Lam(Lambda.Term.var(0)) =>
            return 1.5
        Lam(b) =>
            return 2.5
        App(f, a) =>
            return 3.5
        _ =>
            return 0.25

define omega() : Lambda.Term !{} =
    return App(Lam(App(Lambda.Term.var(0), Lambda.Term.var(0))), Lam(App(Lambda.Term.var(0), Lambda.Term.var(0))))
"""

_MODEL = """\
object Resp : FinSet 3

program model : Resp -> Real 1
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let t <- omega()
    let w <- weight(t)
    let m = mu + w
    observe y : Resp <- Normal(loc=m, scale=1.0)
    return mu

export model
"""


def _render(body: str, target: str) -> str:
    module = parse(_DECLARATIONS + "\n" + body + "\n" + _MODEL)
    try:
        return transpile(module, target=target).decode("utf-8")
    except UnsupportedConstruct as refused:
        return "refused: " + " ".join(sorted(refused.kinds))


@pytest.mark.parametrize("target", sorted(available_targets()))
def test_every_target_renders_quotations_as_their_constructor_trees(
    target: str,
) -> None:
    quoted = _render(_QUOTED, target)
    by_hand = _render(_BY_HAND, target)
    assert quoted == by_hand
    assert quoted.strip()
