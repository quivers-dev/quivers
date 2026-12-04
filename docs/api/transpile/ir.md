# Structural IR

Renderers take a structural
[intermediate representation](../../semantics/transpile-architecture.md#2-the-ir) (IR). Each
distribution node retains the parameters and support of the source operation. Once the operation
is fixed, the backend selects the corresponding target syntax.

Deterministic bindings and computation calls retain their checked scalar carrier
through `ConstraintSpec`: `CSBoolean` represents Boolean values, `CSInteger`
represents unrestricted integers, and real-valued bindings use `CSReal`.
A runtime `Nat` input additionally retains its nonnegative boundary restriction;
arithmetic on that input still has the integer carrier.

::: quivers.transpile.ir
