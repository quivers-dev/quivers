# Module build

The compiler's stages as queries over a module graph: each module is checked against the
interfaces of its imports, so an edit to a private body re-checks that module alone.

::: quivers.incremental.pipeline
