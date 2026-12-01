# Packages

`quivers.packages` reads package manifests, resolves builds, pins them in lockfiles, computes
versions from interface diffs, and migrates dependents along dependency lenses. The surface is in
[packages, lockfiles, and versions](../../reference/qvr/packages.md) and the rules in
[packages and dependency lenses](../../semantics/packages.md).

| Page | Contents |
| --- | --- |
| [Manifests and versions](manifest.md) | `qvr.toml`, semantic versions, compatibility lines |
| [Resolution](resolve.md) | package sources, minimal version selection, explanations |
| [Lockfiles and indexes](lockfile.md) | `qvr.lock`, index repositories, the git cache |
| [Workspaces](workspace.md) | building packages, pins, and the package boundary |
| [Interfaces and versions](bump.md) | semantic interfaces, interface diffs, releases |
| [Dependency lenses](lenses.md) | lenses and the migration of dependents and run records |

::: quivers.packages
