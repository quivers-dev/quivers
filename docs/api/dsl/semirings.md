# Semirings

Select the [semiring](../../semantics/semirings.md) in which a deduction runs.
[`check_instance`][quivers.dsl.semirings.check_instance] checks the instance against its theory
and checks for a fixpoint when the deduction is cyclic.
[`free_chart`][quivers.dsl.semirings.free_chart] builds the chart in the free commutative
semiring, and [`specialize`][quivers.dsl.semirings.specialize] evaluates it along a
homomorphism. The [semirings reference](../../reference/qvr/semirings.md) lists the declarations
and the [semantics](../../semantics/semirings.md) states their guarantees.

::: quivers.dsl.semirings
