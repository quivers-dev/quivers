# Digests

Every identity, value fingerprint, and content hash in the checked core is a digest made by this
module. Inside [`recording_name`][quivers.qiec.digests.recording_name], the digests whose input
depends on a placeholder module name are recorded, and
[`NameRecord.renaming`][quivers.qiec.digests.NameRecord.renaming] re-derives them under another
name, which is how a fit and its experiment plan share one lowering of a program.

::: quivers.qiec.digests
