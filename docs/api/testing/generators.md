# Generators and shrinking

Each checked type a property quantifies over has a
[`Generator`](#quivers.testing.generators.Generator), built from the type's structure by
[`generator_for`](#quivers.testing.generators.generator_for): it enumerates a finite type, draws a
value of a given size from an infinite one, and shrinks a failing value.

::: quivers.testing.generators
