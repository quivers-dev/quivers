# Packages

To reproduce a package build, read its manifest, resolve the dependencies, and record the chosen
builds in a lockfile. The package tools also classify interface changes for versioning and
migrate dependents through a dependency lens. The
[package reference](../../reference/qvr/packages.md) describes the inputs, and the
[semantics](../../semantics/packages.md) defines the migration and resolution rules.

| Page | Contents |
| --- | --- |
| [Manifests and versions](manifest.md) | `qvr.toml`, semantic versions, compatibility lines |
| [Resolution](resolve.md) | package sources, minimal version selection, explanations |
| [Lockfiles and indexes](lockfile.md) | `qvr.lock`, data pins, index repositories, atproto packages and grants, the git cache |
| [Workspaces](workspace.md) | building packages, pins, and the package boundary |
| [Interfaces and versions](bump.md) | semantic interfaces, interface diffs, releases |
| [Names and records](records.md) | writing qualified package names into sources, checking and changing published records |
| [Dependency lenses](lenses.md) | lenses and the migration of dependents and run records |

::: quivers.packages
