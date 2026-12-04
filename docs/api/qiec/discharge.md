# Discharge

Discharge replaces each handled request with the answer of its clause, eliminating the
[authored handler](../../reference/qvr/effects-and-handlers.md#discharged-handlers) installation.
The [compiled runtime](../../reference/qvr/probabilistic-programs.md#which-calls-are-fit) and
targets without handler support read the equivalent computation.
The [effect semantics](../../semantics/effects.md#82-static-discharge) states the rewrite and its
correctness conditions.

::: quivers.qiec.discharge

## Evidence passing

A tail-resumptive handler is compiled before the rewriting above: each request it answers becomes
the clause's code at the request site, and each computation the request is reached through is
specialized to the handler. `continuation_captures` lists every authored installation and every
resumption a module still contains, which is empty for a module whose handlers were all
tail-resumptive. The [reference](../../reference/qvr/effects-and-handlers.md#discharged-handlers)
describes when a handler qualifies.

::: quivers.qiec.evidence_passing
