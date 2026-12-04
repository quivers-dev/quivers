# `quivers.transpile`

[Transpilation](../../semantics/transpile-architecture.md#1-the-shared-pipeline) writes a
checked QVR module in another probabilistic programming language if its operations are available
there. Validation checks the generated syntax and
[compares log densities at fixed latent values](../../semantics/transpile-correctness/index.md#2-correctness-criterion).
Import public names from `quivers.transpile`. The module pages identify the leaf modules that
define the constants and type aliases.

::: quivers.transpile
    options:
      members:
        - transpile
        - available_targets
        - UnsupportedConstruct
        - RefusedDeclaration
        - unsupported_for
        - Backend
        - STAN_LIKE
        - PYTHON_DEEP
        - CHURCH_LIKE
        - CATEGORICAL_METADATA_IGNORABLE
        - QIEC_SURFACE
        - EmitPretty
        - parser_registry
        - target_protocol
        - FAMILY_META
        - MarginalizeAtomSet
        - DYNAMIC_TARGET_LANGUAGES
        - TARGET_NAME_SEPARATOR
        - QiecFeature
        - EmitFn
