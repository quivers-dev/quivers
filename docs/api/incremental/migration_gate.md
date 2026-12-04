# Migration hash gate

Run `qvr hash --check-migrations` to check that each syntactic migration hop preserves every
core hash. CI runs the same check against the full corpus.

::: quivers.incremental.migration_gate
