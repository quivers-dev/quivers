# Generators and shrinking

For a checked type, [`generator_for`](#quivers.testing.generators.generator_for) constructs a
[`Generator`](#quivers.testing.generators.Generator) from the type's structure. It can enumerate
a finite type, sample at a requested size from an infinite type, and shrink a counterexample
after failure.

::: quivers.testing.generators
