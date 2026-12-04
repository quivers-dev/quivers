# Score units

If a score decomposes into one log weight per
[unit](../../semantics/programs.md#271-units-and-row-scores), its [trace](trace_types.md)
includes a `SiteUnits` record. The record associates each response row with its unit and stores
the unit log weights. For a response that factors by row, it also stores the row log
likelihoods. If a row-level likelihood is unavailable, `UnfactoredObservationError` explains why
and identifies the relevant program.

::: quivers.effects.units
