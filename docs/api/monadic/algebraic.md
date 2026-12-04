# Algebraic Effects

An [algebraic effect](https://en.wikipedia.org/wiki/Effect_system) separates an operation
request from the computation that answers it
[@plotkin2003algebraic; @plotkin2009handlers; @bauer2015programming]. A
[handler](../../guides/effects.md#algebraic-effects-handlers) chooses an answer and determines
how execution resumes, so the same request tree can have
[different interpretations](../../semantics/effects.md#2-typeclass-denotations). In Python,
`Operation`, `EffectSignature`, `Handler`, and `FreeMonad` construct and interpret those trees.
The [QVR reference](../../reference/qvr/effects-and-handlers.md) describes the corresponding
source declarations.

::: quivers.monadic.algebraic
