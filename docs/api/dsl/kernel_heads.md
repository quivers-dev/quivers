# Learned kernel heads

A bare `~ Family` kernel morphism learns its family's parameters from each input. This module
lays those parameters out over the morphism's codomain from the family registry: the heads a
[`FamilySpec`](../continuous/family_spec.md#quivers.continuous.family_spec.FamilySpec) declares
and the ranks, constraints and shapes of the family's semantic record. The reference machine and
the latent-weight expansion read the layout, and the compiled runtime's conditional class reads
the same rows.

::: quivers.dsl.kernel_heads
