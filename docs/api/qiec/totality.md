# Totality

The size-change check proves a set of pure [QIEC](index.md) computations total
[@lee2001sizechange]. It reads each body abstractly, records for every call how each
argument relates to the caller's parameters, and composes those relations to closure;
a computation is proved total when every cycle of calls has an argument that strictly
decreases along it. The [computations reference](../../reference/qvr/computations.md#totality)
states which values count as smaller and where Quivers requires the proof.

::: quivers.qiec.totality
