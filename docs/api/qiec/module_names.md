# Module names

A module lowered once under a placeholder name is given a real name by
[`renamed`][quivers.qiec.module_names.renamed], which rewrites every string of the lowering under a
[`Renaming`][quivers.qiec.digests.Renaming] and refuses a result that still spells the placeholder.

::: quivers.qiec.module_names
