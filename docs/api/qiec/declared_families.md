# Declared families and bijectors

A `distribution` or `bijector` declaration in QVR gives a law or a bijection by its member
computations ([declared distributions](../../reference/qvr/declared-distributions.md)). The checked
module records each as a [`DeclaredFamily`][quivers.qiec.declared_families.DeclaredFamily] or a
[`DeclaredBijector`][quivers.qiec.declared_families.DeclaredBijector], whose contract the checker
reads as it reads a registered family's or bijector's. The role constants name the members a
declaration may give, and [`solve_binders`][quivers.qiec.declared_families.solve_binders] reads a
declaration's static binders off the shapes of its parameters and value.

::: quivers.qiec.declared_families

::: quivers.qiec.declared_bijectors
