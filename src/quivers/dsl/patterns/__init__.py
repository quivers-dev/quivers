"""Pattern matching for QIEC values: resolution, coverage, and compilation.

A ``case`` or destructuring ``let`` is elaborated in four steps, none of
which changes the QIEC core:

1. [`resolution`][quivers.dsl.patterns.resolution] resolves each authored
   pattern against the type it is checked against, so a constructor name
   is read in the family the type selects and a bare name becomes either a
   nullary constructor or a variable;
2. [`coverage`][quivers.dsl.patterns.coverage] checks exhaustiveness and
   redundancy with guard trees, as in Lower Your Guards, reporting a
   witness for every missing case;
3. [`decision`][quivers.dsl.patterns.decision] compiles the clause matrix
   to a decision tree, as in Maranget's compilation of pattern matching,
   testing each value at most once on every path;
4. the elaborator lowers the tree to the existing one-level core ``case``
   and ``if``, sharing branch bodies through generated selector families
   when the tree would otherwise copy them.

The matching structure of a type (its alternatives, which of them a static
index rules out, and the types of their fields) comes from
[`structures`][quivers.dsl.patterns.structures], which other features
extend through its provider registry.
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.dsl.patterns.structures import (
        SumStructure,
    )
    from quivers.dsl.patterns.coverage import (
        Clause,
        CoverageReport,
        Redundancy,
        check_coverage,
    )
    from quivers.dsl.patterns.decision import (
        Branch,
        DecisionTree,
        Leaf,
        Node,
        Occurrence,
        Row,
        StaticBinding,
        Switch,
        ValueBinding,
        compile_match,
        parse_step,
        step,
        leaf_counts,
        lowered_size,
    )
    from quivers.dsl.patterns.resolution import (
        PatternError,
        PatternResolver,
        RAlternative,
        RAs,
        RBinder,
        RLiteral,
        ROr,
        RVariable,
        RWildcard,
        ResolvedPattern,
        StructureOf,
        resolution_statics,
    )
    from quivers.dsl.patterns.statics import (
        StaticVariable,
        abstract,
        binder_for,
        free_statics,
        variable_for,
    )
    from quivers.dsl.patterns.structures import (
        Alternative,
        BranchBody,
        FALSE,
        FamilyStructure,
        FiniteStructure,
        LiteralStructure,
        Lowering,
        MatchStructure,
        StructureProvider,
        TRUE,
        UNIT_VALUE,
        branch_equations,
        RecordStructure,
        VariantStructure,
        register_structure_provider,
        structure_of,
        tuple_alternative,
    )
    from quivers.dsl.patterns.unification import (
        META,
        Solution,
        apply,
        metavariables,
        unify,
        unsolved,
    )

__all__ = [
    "SumStructure",
    "Clause",
    "CoverageReport",
    "Redundancy",
    "check_coverage",
    "Branch",
    "DecisionTree",
    "Leaf",
    "Node",
    "Occurrence",
    "Row",
    "StaticBinding",
    "Switch",
    "ValueBinding",
    "compile_match",
    "parse_step",
    "step",
    "leaf_counts",
    "lowered_size",
    "PatternError",
    "PatternResolver",
    "RAlternative",
    "RAs",
    "RBinder",
    "RLiteral",
    "ROr",
    "RVariable",
    "RWildcard",
    "ResolvedPattern",
    "StructureOf",
    "resolution_statics",
    "StaticVariable",
    "abstract",
    "binder_for",
    "free_statics",
    "variable_for",
    "Alternative",
    "BranchBody",
    "FALSE",
    "FamilyStructure",
    "FiniteStructure",
    "LiteralStructure",
    "Lowering",
    "MatchStructure",
    "StructureProvider",
    "TRUE",
    "UNIT_VALUE",
    "branch_equations",
    "RecordStructure",
    "VariantStructure",
    "register_structure_provider",
    "structure_of",
    "tuple_alternative",
    "META",
    "Solution",
    "apply",
    "metavariables",
    "unify",
    "unsolved",
]

__getattr__, __dir__ = lazy_package(__name__)
