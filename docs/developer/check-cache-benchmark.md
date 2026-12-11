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

## Runs from the checked-module cache

`qvr run FILE` also keeps the checked module itself (namespace `checked-module`), keyed by the
root file's path and bytes, the `--root` directories, and the engine identity, and checked on each
read against the digest of every other file the check read: imported modules, relation tables, and
the package's manifest and lockfile. A run of an unchanged module reads it instead of checking the
module graph. Each entry is a pickle signed with HMAC-SHA256 under a key in the user's configuration
directory, and an entry whose signature is not that key's is removed without being unpickled. Measured on a study module with eight text relations (62 generated queries), load
average 3.4 to 4:

| Run of `mass("ab")` | Wall s | CPU s |
| --- | --- | --- |
| before the cache (meta-phase caches only) | 18.6 to 20.1 | 2.1 import, 14.7 command |
| first run, which checks and keeps the module | 15.1 | |
| later runs | 6.3 to 7.4 | 1.9 import, 1.1 command |

Of the 1.1 s command, reading the entry is 0.6 s (unpickling and resolving the registry), the
typed-hole check 0.15 s, and the evaluation the rest. Importing the command line, about 2 s, is now
most of a warm run; torch is about 1 s of it.
