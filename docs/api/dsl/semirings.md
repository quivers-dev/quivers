# Semirings

[Semiring](../../semantics/semirings.md) instances, the semiring a deduction runs in, the check that a cyclic deduction has a
fixpoint, and the free instance of a deduction with its specializations.
[`check_instance`][quivers.dsl.semirings.check_instance] checks an instance against its theory,
[`free_chart`][quivers.dsl.semirings.free_chart] computes a deduction's chart in the free
commutative semiring, and [`specialize`][quivers.dsl.semirings.specialize] evaluates it along a
homomorphism. The [semirings reference](../../reference/qvr/semirings.md) describes the surface,
and [the semantics](../../semantics/semirings.md) states the constructions and guarantees.

::: quivers.dsl.semirings
