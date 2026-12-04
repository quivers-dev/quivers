# Batched evaluation

To
[score several positions in one pass](../../guides/inference-mcmc.md#densities-at-many-positions),
call [`PotentialFn.log_density_batch`](../inference/mcmc.md#quivers.inference.mcmc.PotentialFn).
Each [Python score step](../continuous/program_steps.md#quivers.continuous.program_steps.Score)
or
[distribution morphism](../continuous/morphisms.md#quivers.continuous.morphisms.ContinuousMorphism)
declares whether it can be evaluated in batch. If a declaration is missing or the terms vary by
position, [`batching_obstacles`](#quivers.effects.batching.batching_obstacles) identifies the
step and [`UnbatchableProgramError`](#quivers.effects.batching.UnbatchableProgramError) reports
it.

::: quivers.effects.batching
