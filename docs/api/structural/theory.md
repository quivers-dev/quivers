# Equational theories

A [`SignatureTheory`][quivers.structural.theories.theory.SignatureTheory] holds the checked equations of a
`syntax` declaration and decides them with rewriting, [normalization by evaluation](https://en.wikipedia.org/wiki/Normalisation_by_evaluation), and equality
saturation ([Equations and normalization §7](../../semantics/equations.md#7-deciding-the-theory)).
`Program.theories` maps each syntax with equations to its theory.

::: quivers.structural.theories.theory
