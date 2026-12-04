# Laws

Each class in the [algebra hierarchy](algebras.md) is
[`Lawful`][quivers.core.laws.Lawful]. It lists the
[`Law`][quivers.core.laws.Law] statements it introduces, and an instance gives a
[`LawClaim`][quivers.core.laws.LawClaim] for each law it has. A law can concern the
carrier itself or the tensors an implementation returns.

A claim is established when its evidence is
[`Proved`][quivers.core.laws.Proved] by a written argument or
[`Decided`][quivers.core.laws.Decided] by a procedure on a stated domain.
[`Tested`][quivers.core.laws.Tested] records finitely many checks in a larger domain,
and [`Assumed`][quivers.core.laws.Assumed] records a declaration.
[Semirings, t-norms, and change of base §8](../../semantics/algebras.md#8-proofs-of-the-claimed-laws)
gives the arguments for the shipped classes.

::: quivers.core.laws
    options:
      filters:
        - "!^_"
