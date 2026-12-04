# Family Registry

[`FamilySpec`](#quivers.continuous.family_spec.FamilySpec) records the parameter names,
support, output representation, and constructors for a distribution family.
[`FAMILY_REGISTRY`](#quivers.continuous.family_spec.FAMILY_REGISTRY) is the lookup table for
inline builders and conditional families. After calling
[`register_family`](#quivers.continuous.family_spec.register_family), call
[`reload_inline_registry`](inline.md#quivers.continuous.inline.reload_inline_registry) to
refresh the inline constructors.

Checked QVR source also needs the family's parameter contract, and each renderer needs
a target mapping. The specification also separates
[batch and event shapes](https://pyro.ai/examples/tensor_shapes.html#Distributions-shapes:-batch_shape-and-event_shape)
[@pyroTensorShapes]. A batch axis indexes independent distributions. An event axis
indexes coordinates of one jointly scored outcome. The `over` and `iid_over` options
state these roles in QVR ([event and batch axes](../../guides/continuous-families.md#event-rank-and-axis-role-syntax)).

::: quivers.continuous.family_spec
