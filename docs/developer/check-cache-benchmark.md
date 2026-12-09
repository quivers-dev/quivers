# Check cache benchmark

What a `qvr check` of a module that imports a standard-library module costs, cold and warm, with
the project cache that keeps the checked meta-phase library and every derived declaration
([`ArtifactStore`][quivers.incremental.store.ArtifactStore], `.qvr/cache`). Measured on two
cores shared with other work (load average 4 to 5), so CPU seconds of the command are given;
wall clock was 1.5 to 3 times longer.

| Module | Cold (CPU s) | Warm (CPU s) |
| --- | --- | --- |
| `import std.data as D` and one trivial define | 38 to 40 | 11.8 |
| `import std.strings as S` and one trivial define | 1.2 | 1.2 |
| importing `quivers.cli` (every command) | 2.1 to 2.4 | 2.1 to 2.4 |

A warm check of the `std.data` module reads its 40 derivations from the store and checks no meta
module; the remaining 11.8 s lowers and checks the run-time declarations of the flat program,
which a whole-program cache of the checked module would also keep. `std.strings` has no meta
phase. Warm time pinned: a warm `qvr check` of a module importing `std.data` takes at most 15 s
CPU on this machine.
