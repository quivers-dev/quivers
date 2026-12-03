# Discharge

Discharge rewrites a computation that installs
[authored handlers](../../reference/qvr/effects-and-handlers.md#discharged-handlers) to an equal one that installs
none, with the answer of each handler clause in place of the request it answers. The
[compiled runtime](../../reference/qvr/probabilistic-programs.md#which-calls-are-fit) and the transpile targets that
render no handler read the result. The rewriting and its correctness are stated in the
[semantics of effects](../../semantics/effects.md#82-static-discharge).

::: quivers.qiec.discharge

## Evidence passing

A tail-resumptive handler is compiled before the rewriting above: each request it answers becomes
the clause's code at the request site, and each computation the request is reached through is
specialized to the handler. `continuation_captures` lists every authored installation and every
resumption a module still contains, which is empty for a module whose handlers were all
tail-resumptive. The [reference](../../reference/qvr/effects-and-handlers.md#discharged-handlers)
describes when a handler qualifies.

::: quivers.qiec.evidence_passing
