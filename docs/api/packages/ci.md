# Repository CI and continuity

`qvr ci` checks a package repository and publishes its releases from its
`.github/qvr-ci.toml` ([reference](../../reference/qvr/packages.md#check-and-release-a-repository-from-ci)).
Continuity evidence records whether a release's commit is an ancestor of a
later release's commit in the later release's repository.

::: quivers.packages.ci


## Release provenance

::: quivers.packages.ci_provenance

::: quivers.packages.continuity

`qvr provenance verify --source` and `qvr provenance attest --check-content` build
the releases a claim names and gather this evidence through
`quivers.packages.provenance_sources`.

::: quivers.packages.provenance_sources
