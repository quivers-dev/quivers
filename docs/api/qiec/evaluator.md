# Evaluator

The [reference machine](../../developer/qiec.md#reference-evaluator) interprets a
[QIEC](index.md) computation by applying one rule per step. As a
[CEK machine](https://en.wikipedia.org/wiki/CEK_Machine), it specifies how a
[well-typed computation](../../tutorials/qvr/10-effects-and-handlers.md#2-write-an-authored-handler)
returns values and handles requests, including
[which continuation resumes](../../reference/qvr/effects-and-handlers.md#handler-declarations)
[@reynolds1972definitional].

::: quivers.qiec.evaluator
