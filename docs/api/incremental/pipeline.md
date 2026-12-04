# Module build

An incremental build checks each module against the interfaces of its imports. Changing a
private body thus re-checks its module without invalidating consumers of an unchanged interface.

::: quivers.incremental.pipeline
