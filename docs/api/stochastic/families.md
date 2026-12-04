# Families

A [finite distribution family](../../guides/stochastic.md#discretized-distribution-families)
maps its parameters to probabilities over finitely many outputs. The discretized
Normal, logit-Normal, Beta, and truncated Normal evaluate the density at evenly
spaced bin centers. Normalizing those values approximates the probabilities
obtained by integrating over the bins.

::: quivers.stochastic.families
