# Declared family runtime

The reference machine scores and samples a law of a declared family through a
[`DeclaredFamilyBackend`][quivers.qiec.declared_runtime.DeclaredFamilyBackend], which runs the
declaration's members over the law's plate. A law nested in another, such as the base of a
censored observation, is hosted by the same backend as a
[`DeclaredHostLaw`][quivers.qiec.declared_runtime.DeclaredHostLaw], so the reference families
measure it by its own tails when the declaration gives them.

::: quivers.qiec.declared_runtime
