"""Stochastic morphisms: Markov kernels over finite sets.

This module provides the probabilistic layer for quivers, implementing
the category **FinStoch** of finite sets and stochastic maps (Markov
kernels). This is the Kleisli category of the Giry monad restricted
to finite sets, where:

- Objects are finite sets (same as the base category).
- Morphisms A -> B are stochastic matrices: tensors of shape
  (|A|, |B|) whose rows sum to 1.
- Composition is standard matrix multiplication.
- Identity is the Kronecker delta.

The package also re-exports `MarkovAlgebra` and its singleton
`MARKOV` from `quivers.core.algebras`, the algebra these morphisms
compose under.

Submodules
----------
morphisms : StochasticMorphism, CategoricalMorphism
families : Discretized distribution families
transforms : condition, mix, factor, normalize
queries : prob, marginal_prob, expectation
giry : GiryMonad, FinStoch
categories : Category types including atoms, slashes, products, unit, modals
semiring : Chart semiring abstractions (LogProb, Viterbi, Boolean, Counting)
schema : Composable rule schemas (functors CategorySystem -> RuleSystem)
rules : Rule systems and the CCG / Lambek presets
span : Span-based CKY components (LexicalAxiom, BinarySpanDeduction, etc.)
parsers, ccg, lambek : Chart parsers
inside : The inside algorithm over a rule system
agenda : The agenda-driven weighted-deduction engine
indexed : Charts indexed on the argument positions rule joins look up
joins : Worst-case optimal joins and variable elimination for rule bodies
planning : Plans for queries over rule presentations
forest : Packed forests of derivations and folds over them
recursion : Linear cyclic systems solved through the algebra's closure
tries : Tries of relations and the intersection step of Generic Join
productions : A grammar's productions grouped by left-hand side
effect_lifts : Effect-lifted rule schemas for deduction systems
deduction : Abstract weighted deductive system framework and its operations
stdlib : Pre-registered deduction systems
"""

from __future__ import annotations

import importlib
from types import FunctionType, GenericAlias
from typing import TYPE_CHECKING, TypeAliasType

if TYPE_CHECKING:
    from quivers.core.algebras import MARKOV, MarkovAlgebra
    from quivers.core.laws import Law
    from quivers.qiec.contracts import ComplexityClaim
    from quivers.stochastic.agenda import (
        Agenda,
        ReportsWork,
        COMPONENT_FIELDS,
        AgendaResult,
        Bindings,
        Chart,
        ChartReveal,
        ChartView,
        CorpusChart,
        DeductionSystem,
        FIFOAgenda,
        HashChart,
        Completion,
        InferenceRule,
        Item,
        LIFOAgenda,
        Pattern,
        PriorityQueueAgenda,
        Wildcard,
        Computed,
        astar_agenda,
        cky_agenda,
        depth_first_agenda,
        earley_agenda,
        instantiate,
        knuth_agenda,
        make_wildcard,
        match,
        run_agenda,
        semi_naive_agenda,
        viterbi_agenda,
    )
    from quivers.stochastic.joins import (
        AGMBound,
        Atom,
        BodyQuery,
        ELIMINATION_LAWS,
        ELIMINATION_WORK,
        ENUMERATION_LAWS,
        Elimination,
        EliminationStep,
        GENERIC_JOIN_WORK,
        JoinCounter,
        JoinRefusal,
        JoinRefused,
        JoinWork,
        Relation,
        agm_bound,
        body_query,
        eliminate,
        elimination_order,
        enumerate_aggregate,
        generic_join,
        relations,
    )
    from quivers.stochastic.forest import (
        DerivationForest,
        ForestEdge,
        ForestRefusal,
        ForestRefused,
        build_forest,
        edge_weight,
        encoder_interpretation,
        expected_embedding,
        fold_derivations,
        fold_derivations_many,
        forest_fold,
        forest_folds,
        nonlinear_fold,
    )
    from quivers.stochastic.indexed import (
        ChartWork,
        IndexedChart,
        JoinStep,
        RuleJoinPlan,
        index_variables,
        join_plans,
        join_order,
        index_variables_of,
        generic_joinable,
        flat_pattern,
        TrieNode,
        side_condition_holds,
    )
    from quivers.stochastic.recursion import (
        Component,
        CyclicRefusal,
        CyclicRefused,
        CyclicWork,
        Side,
        components,
        solve,
        Divergent,
        NewtonComponent,
        PolynomialSolution,
        solve_polynomial,
    )
    from quivers.stochastic.planning import (
        NEWTON_ALGORITHM,
        NEWTON_MEASURES,
        NEWTON_WORK,
        SPAN_ALGORITHM,
        SPAN_MEASURES,
        SPAN_RECOGNITION_ALGORITHM,
        SPAN_RECOGNITION_WORK,
        SPAN_WORK,
        FOREST_ALGORITHM,
        CYCLIC_WORK,
        CYCLIC_ALGORITHM,
        EVALUATION_MEASURES,
        CYCLIC_MEASURES,
        FOREST_WORK,
        TWO_PASS_ALGORITHM,
        RECOMPUTED_TWO_PASS_WORK,
        TWO_PASS_LAWS,
        TWO_PASS_WORK,
        Alternative,
        Evaluation,
        MeasureCertificate,
        MeasureComponent,
        Plan,
        PlanRecord,
        PlanRefusal,
        PlanRefused,
        acyclicity_certificate,
        rule_joins,
        with_requested_evidence,
        RuleJoin,
        plan,
    )
    from quivers.stochastic.categories import (
        BUILTIN_CONSTRUCTOR_NAMES,
        AtomicCategory,
        Category,
        CategorySystem,
        ModalCategory,
        ProductCategory,
        SlashCategory,
        UnitCategory,
    )
    from quivers.stochastic.ccg import (
        CCGParser,
    )
    from quivers.stochastic.effect_lifts import (
        class_directed_lifts,
        lift_rule_set,
        make_swap_schema,
        swap_rule_set,
    )
    from quivers.stochastic.families import (
        DiscretizedBeta,
        DiscretizedLogitNormal,
        DiscretizedNormal,
        DiscretizedTruncatedNormal,
    )
    from quivers.stochastic.giry import (
        FinStoch,
        GiryMonad,
    )
    from quivers.stochastic.inside import (
        InsideAlgorithm,
    )
    from quivers.stochastic.lambek import (
        LambekParser,
    )
    from quivers.stochastic.morphisms import (
        CategoricalMorphism,
        StochasticMorphism,
        stochastic,
    )
    from quivers.stochastic.parsers import (
        ChartParser,
    )
    from quivers.stochastic.productions import (
        Production,
        ProductionGroup,
        ProductionKey,
        ProductionWeights,
    )
    from quivers.stochastic.queries import (
        expectation,
        marginal_prob,
        prob,
    )
    from quivers.stochastic.rules import (
        RuleSystem,
        ccg_rules,
        custom_rules,
        lambek_rules,
    )
    from quivers.stochastic.schema import (
        ADJUNCTION_UNITS,
        CCG,
        COMMUTATIVE_EVALUATION,
        CROSSED_COMPOSITION,
        EVALUATION,
        HARMONIC_COMPOSITION,
        LAMBEK,
        LP,
        MODAL_APPLICATION,
        MODAL_ELIMINATION,
        MODAL_INTRODUCTION,
        NL,
        SCHEMA_REGISTRY,
        schema_presentation,
        TENSOR_INTRODUCTION,
        TENSOR_PROJECTION,
        UNIT_ELIMINATION,
        UNIT_INTRODUCTION,
        BackwardApplication,
        BackwardComposition,
        BackwardCrossedComposition,
        BinaryRuleSchema,
        CommutativeBackwardApplication,
        CommutativeForwardApplication,
        ForwardApplication,
        ForwardComposition,
        ForwardCrossedComposition,
        GeneralizedComposition,
        LeftLifting,
        LeftProjection,
        LeftUnitElimination,
        ModalApplication,
        ModalInjection,
        ModalProjection,
        PatternBinarySchema,
        PatternUnarySchema,
        RightLifting,
        RightProjection,
        RightUnitElimination,
        RuleSchema,
        TensorIntroduction,
        UnaryRuleSchema,
        UnionSchema,
        UnitCoercion,
        WeightedSchema,
        generalized_composition,
    )
    from quivers.stochastic.semiring import (
        BOOLEAN,
        COUNTING,
        LOG_PROB,
        VITERBI,
        BooleanSemiring,
        ChartSemiring,
        CountingSemiring,
        LogProbSemiring,
        ViterbiSemiring,
        CHART_SEMIRINGS,
        GODEL,
        GodelSemiring,
        MarkovSemiring,
        SUM_PRODUCT,
        TROPICAL,
        TropicalSemiring,
        chart_semiring,
    )
    from quivers.stochastic.span import (
        BinarySpanDeduction,
        CKYSchedule,
        LexicalAxiom,
        SpanChart,
        SpanGoal,
        UnarySpanDeduction,
        SpanGrammar,
        SpanRefused,
        SpanRule,
        SpanWork,
        span_grammar,
        span_inside,
        span_recognize,
    )
    from quivers.stochastic.tries import (
        Trie,
        TrieCounter,
        descend,
        insert,
        intersect,
    )
    from quivers.stochastic.transforms import (
        ConditionedMorphism,
        FactoredMorphism,
        MixtureMorphism,
        NormalizedMorphism,
        condition,
        factor,
        mix,
        normalize,
    )

_LAZY_EXPORTS: dict[str, str] = {
    "MarkovAlgebra": "quivers.core.algebras",
    "MARKOV": "quivers.core.algebras",
    "StochasticMorphism": "quivers.stochastic.morphisms",
    "CategoricalMorphism": "quivers.stochastic.morphisms",
    "stochastic": "quivers.stochastic.morphisms",
    "DiscretizedNormal": "quivers.stochastic.families",
    "DiscretizedLogitNormal": "quivers.stochastic.families",
    "DiscretizedBeta": "quivers.stochastic.families",
    "DiscretizedTruncatedNormal": "quivers.stochastic.families",
    "ConditionedMorphism": "quivers.stochastic.transforms",
    "condition": "quivers.stochastic.transforms",
    "MixtureMorphism": "quivers.stochastic.transforms",
    "mix": "quivers.stochastic.transforms",
    "FactoredMorphism": "quivers.stochastic.transforms",
    "factor": "quivers.stochastic.transforms",
    "NormalizedMorphism": "quivers.stochastic.transforms",
    "normalize": "quivers.stochastic.transforms",
    "prob": "quivers.stochastic.queries",
    "marginal_prob": "quivers.stochastic.queries",
    "expectation": "quivers.stochastic.queries",
    "GiryMonad": "quivers.stochastic.giry",
    "FinStoch": "quivers.stochastic.giry",
    "Category": "quivers.stochastic.categories",
    "AtomicCategory": "quivers.stochastic.categories",
    "SlashCategory": "quivers.stochastic.categories",
    "ProductCategory": "quivers.stochastic.categories",
    "UnitCategory": "quivers.stochastic.categories",
    "ModalCategory": "quivers.stochastic.categories",
    "BUILTIN_CONSTRUCTOR_NAMES": "quivers.stochastic.categories",
    "CategorySystem": "quivers.stochastic.categories",
    "ChartSemiring": "quivers.stochastic.semiring",
    "LogProbSemiring": "quivers.stochastic.semiring",
    "ViterbiSemiring": "quivers.stochastic.semiring",
    "BooleanSemiring": "quivers.stochastic.semiring",
    "CountingSemiring": "quivers.stochastic.semiring",
    "LOG_PROB": "quivers.stochastic.semiring",
    "VITERBI": "quivers.stochastic.semiring",
    "BOOLEAN": "quivers.stochastic.semiring",
    "COUNTING": "quivers.stochastic.semiring",
    "CHART_SEMIRINGS": "quivers.stochastic.semiring",
    "GODEL": "quivers.stochastic.semiring",
    "GodelSemiring": "quivers.stochastic.semiring",
    "MarkovSemiring": "quivers.stochastic.semiring",
    "SUM_PRODUCT": "quivers.stochastic.semiring",
    "TROPICAL": "quivers.stochastic.semiring",
    "TropicalSemiring": "quivers.stochastic.semiring",
    "chart_semiring": "quivers.stochastic.semiring",
    "RuleSchema": "quivers.stochastic.schema",
    "UnionSchema": "quivers.stochastic.schema",
    "WeightedSchema": "quivers.stochastic.schema",
    "BinaryRuleSchema": "quivers.stochastic.schema",
    "UnaryRuleSchema": "quivers.stochastic.schema",
    "ForwardApplication": "quivers.stochastic.schema",
    "BackwardApplication": "quivers.stochastic.schema",
    "ForwardComposition": "quivers.stochastic.schema",
    "BackwardComposition": "quivers.stochastic.schema",
    "ForwardCrossedComposition": "quivers.stochastic.schema",
    "BackwardCrossedComposition": "quivers.stochastic.schema",
    "CommutativeForwardApplication": "quivers.stochastic.schema",
    "CommutativeBackwardApplication": "quivers.stochastic.schema",
    "TensorIntroduction": "quivers.stochastic.schema",
    "LeftUnitElimination": "quivers.stochastic.schema",
    "RightUnitElimination": "quivers.stochastic.schema",
    "ModalApplication": "quivers.stochastic.schema",
    "RightLifting": "quivers.stochastic.schema",
    "LeftLifting": "quivers.stochastic.schema",
    "LeftProjection": "quivers.stochastic.schema",
    "RightProjection": "quivers.stochastic.schema",
    "UnitCoercion": "quivers.stochastic.schema",
    "ModalInjection": "quivers.stochastic.schema",
    "ModalProjection": "quivers.stochastic.schema",
    "GeneralizedComposition": "quivers.stochastic.schema",
    "PatternBinarySchema": "quivers.stochastic.schema",
    "PatternUnarySchema": "quivers.stochastic.schema",
    "EVALUATION": "quivers.stochastic.schema",
    "HARMONIC_COMPOSITION": "quivers.stochastic.schema",
    "CROSSED_COMPOSITION": "quivers.stochastic.schema",
    "COMMUTATIVE_EVALUATION": "quivers.stochastic.schema",
    "ADJUNCTION_UNITS": "quivers.stochastic.schema",
    "TENSOR_INTRODUCTION": "quivers.stochastic.schema",
    "TENSOR_PROJECTION": "quivers.stochastic.schema",
    "UNIT_INTRODUCTION": "quivers.stochastic.schema",
    "UNIT_ELIMINATION": "quivers.stochastic.schema",
    "MODAL_INTRODUCTION": "quivers.stochastic.schema",
    "MODAL_ELIMINATION": "quivers.stochastic.schema",
    "MODAL_APPLICATION": "quivers.stochastic.schema",
    "generalized_composition": "quivers.stochastic.schema",
    "CCG": "quivers.stochastic.schema",
    "LAMBEK": "quivers.stochastic.schema",
    "NL": "quivers.stochastic.schema",
    "LP": "quivers.stochastic.schema",
    "SCHEMA_REGISTRY": "quivers.stochastic.schema",
    "schema_presentation": "quivers.stochastic.schema",
    "RuleSystem": "quivers.stochastic.rules",
    "ccg_rules": "quivers.stochastic.rules",
    "lambek_rules": "quivers.stochastic.rules",
    "custom_rules": "quivers.stochastic.rules",
    "LexicalAxiom": "quivers.stochastic.span",
    "SpanChart": "quivers.stochastic.span",
    "SpanGrammar": "quivers.stochastic.span",
    "SpanRefused": "quivers.stochastic.span",
    "SpanRule": "quivers.stochastic.span",
    "SpanWork": "quivers.stochastic.span",
    "span_grammar": "quivers.stochastic.span",
    "span_inside": "quivers.stochastic.span",
    "span_recognize": "quivers.stochastic.span",
    "BinarySpanDeduction": "quivers.stochastic.span",
    "UnarySpanDeduction": "quivers.stochastic.span",
    "SpanGoal": "quivers.stochastic.span",
    "CKYSchedule": "quivers.stochastic.span",
    "ChartParser": "quivers.stochastic.parsers",
    "CCGParser": "quivers.stochastic.ccg",
    "LambekParser": "quivers.stochastic.lambek",
    "InsideAlgorithm": "quivers.stochastic.inside",
    "Item": "quivers.stochastic.agenda",
    "Wildcard": "quivers.stochastic.agenda",
    "Computed": "quivers.stochastic.agenda",
    "make_wildcard": "quivers.stochastic.agenda",
    "Pattern": "quivers.stochastic.agenda",
    "Bindings": "quivers.stochastic.agenda",
    "Completion": "quivers.stochastic.agenda",
    "InferenceRule": "quivers.stochastic.agenda",
    "instantiate": "quivers.stochastic.agenda",
    "match": "quivers.stochastic.agenda",
    "Chart": "quivers.stochastic.agenda",
    "HashChart": "quivers.stochastic.agenda",
    "ChartReveal": "quivers.stochastic.agenda",
    "ChartView": "quivers.stochastic.agenda",
    "CorpusChart": "quivers.stochastic.agenda",
    "Agenda": "quivers.stochastic.agenda",
    "ReportsWork": "quivers.stochastic.agenda",
    "COMPONENT_FIELDS": "quivers.stochastic.agenda",
    "FIFOAgenda": "quivers.stochastic.agenda",
    "LIFOAgenda": "quivers.stochastic.agenda",
    "PriorityQueueAgenda": "quivers.stochastic.agenda",
    "AgendaResult": "quivers.stochastic.agenda",
    "run_agenda": "quivers.stochastic.agenda",
    "DeductionSystem": "quivers.stochastic.agenda",
    "cky_agenda": "quivers.stochastic.agenda",
    "earley_agenda": "quivers.stochastic.agenda",
    "viterbi_agenda": "quivers.stochastic.agenda",
    "astar_agenda": "quivers.stochastic.agenda",
    "knuth_agenda": "quivers.stochastic.agenda",
    "depth_first_agenda": "quivers.stochastic.agenda",
    "semi_naive_agenda": "quivers.stochastic.agenda",
    "Production": "quivers.stochastic.productions",
    "ProductionGroup": "quivers.stochastic.productions",
    "ProductionKey": "quivers.stochastic.productions",
    "ProductionWeights": "quivers.stochastic.productions",
    "ChartWork": "quivers.stochastic.indexed",
    "IndexedChart": "quivers.stochastic.indexed",
    "bound_variables": "quivers.stochastic.indexed",
    "guard_holds": "quivers.stochastic.indexed",
    "views_match": "quivers.stochastic.indexed",
    "JoinStep": "quivers.stochastic.indexed",
    "RuleJoinPlan": "quivers.stochastic.indexed",
    "index_variables": "quivers.stochastic.indexed",
    "join_plans": "quivers.stochastic.indexed",
    "join_order": "quivers.stochastic.indexed",
    "index_variables_of": "quivers.stochastic.indexed",
    "generic_joinable": "quivers.stochastic.indexed",
    "flat_pattern": "quivers.stochastic.indexed",
    "TrieNode": "quivers.stochastic.indexed",
    "Alternative": "quivers.stochastic.planning",
    "Evaluation": "quivers.stochastic.planning",
    "MeasureCertificate": "quivers.stochastic.planning",
    "MeasureComponent": "quivers.stochastic.planning",
    "Plan": "quivers.stochastic.planning",
    "PlanRecord": "quivers.stochastic.planning",
    "PlanRefusal": "quivers.stochastic.planning",
    "PlanRefused": "quivers.stochastic.planning",
    "RECOMPUTED_TWO_PASS_WORK": "quivers.stochastic.planning",
    "TWO_PASS_LAWS": "quivers.stochastic.planning",
    "TWO_PASS_WORK": "quivers.stochastic.planning",
    "acyclicity_certificate": "quivers.stochastic.planning",
    "rule_joins": "quivers.stochastic.planning",
    "with_requested_evidence": "quivers.stochastic.planning",
    "RuleJoin": "quivers.stochastic.planning",
    "plan": "quivers.stochastic.planning",
    "AGMBound": "quivers.stochastic.joins",
    "Atom": "quivers.stochastic.joins",
    "BodyQuery": "quivers.stochastic.joins",
    "ELIMINATION_LAWS": "quivers.stochastic.joins",
    "ELIMINATION_WORK": "quivers.stochastic.joins",
    "ENUMERATION_LAWS": "quivers.stochastic.joins",
    "Elimination": "quivers.stochastic.joins",
    "EliminationStep": "quivers.stochastic.joins",
    "GENERIC_JOIN_WORK": "quivers.stochastic.joins",
    "JoinCounter": "quivers.stochastic.joins",
    "JoinRefusal": "quivers.stochastic.joins",
    "JoinRefused": "quivers.stochastic.joins",
    "JoinWork": "quivers.stochastic.joins",
    "Relation": "quivers.stochastic.joins",
    "agm_bound": "quivers.stochastic.joins",
    "body_query": "quivers.stochastic.joins",
    "eliminate": "quivers.stochastic.joins",
    "elimination_order": "quivers.stochastic.joins",
    "enumerate_aggregate": "quivers.stochastic.joins",
    "generic_join": "quivers.stochastic.joins",
    "relations": "quivers.stochastic.joins",
    "side_condition_holds": "quivers.stochastic.indexed",
    "DerivationForest": "quivers.stochastic.forest",
    "ForestEdge": "quivers.stochastic.forest",
    "ForestRefusal": "quivers.stochastic.forest",
    "ForestRefused": "quivers.stochastic.forest",
    "build_forest": "quivers.stochastic.forest",
    "edge_weight": "quivers.stochastic.forest",
    "encoder_interpretation": "quivers.stochastic.forest",
    "expected_embedding": "quivers.stochastic.forest",
    "fold_derivations": "quivers.stochastic.forest",
    "fold_derivations_many": "quivers.stochastic.forest",
    "forest_fold": "quivers.stochastic.forest",
    "forest_folds": "quivers.stochastic.forest",
    "nonlinear_fold": "quivers.stochastic.forest",
    "FOREST_ALGORITHM": "quivers.stochastic.planning",
    "CYCLIC_WORK": "quivers.stochastic.planning",
    "CYCLIC_ALGORITHM": "quivers.stochastic.planning",
    "NEWTON_ALGORITHM": "quivers.stochastic.planning",
    "NEWTON_MEASURES": "quivers.stochastic.planning",
    "NEWTON_WORK": "quivers.stochastic.planning",
    "SPAN_ALGORITHM": "quivers.stochastic.planning",
    "SPAN_MEASURES": "quivers.stochastic.planning",
    "SPAN_RECOGNITION_ALGORITHM": "quivers.stochastic.planning",
    "SPAN_RECOGNITION_WORK": "quivers.stochastic.planning",
    "SPAN_WORK": "quivers.stochastic.planning",
    "EVALUATION_MEASURES": "quivers.stochastic.planning",
    "CYCLIC_MEASURES": "quivers.stochastic.planning",
    "FOREST_WORK": "quivers.stochastic.planning",
    "TWO_PASS_ALGORITHM": "quivers.stochastic.planning",
    "Component": "quivers.stochastic.recursion",
    "CyclicRefusal": "quivers.stochastic.recursion",
    "CyclicRefused": "quivers.stochastic.recursion",
    "CyclicWork": "quivers.stochastic.recursion",
    "Side": "quivers.stochastic.recursion",
    "components": "quivers.stochastic.recursion",
    "solve": "quivers.stochastic.recursion",
    "Divergent": "quivers.stochastic.recursion",
    "NewtonComponent": "quivers.stochastic.recursion",
    "PolynomialSolution": "quivers.stochastic.recursion",
    "solve_polynomial": "quivers.stochastic.recursion",
    "Trie": "quivers.stochastic.tries",
    "TrieCounter": "quivers.stochastic.tries",
    "descend": "quivers.stochastic.tries",
    "insert": "quivers.stochastic.tries",
    "intersect": "quivers.stochastic.tries",
    "class_directed_lifts": "quivers.stochastic.effect_lifts",
    "make_swap_schema": "quivers.stochastic.effect_lifts",
    "swap_rule_set": "quivers.stochastic.effect_lifts",
    "lift_rule_set": "quivers.stochastic.effect_lifts",
}

type _LazyExport = (
    type
    | FunctionType
    | GenericAlias
    | TypeAliasType
    | MarkovAlgebra
    | ChartSemiring
    | ComplexityClaim
    | tuple[Law, ...]
    | RuleSchema
    | frozenset[str]
    | dict[str, RuleSchema]
)


def __getattr__(name: str) -> _LazyExport:
    """Resolve a public export from its defining module.

    Category definitions can be imported by core objects without loading
    inference, compilers, or chart parsers through this package facade.

    Parameters
    ----------
    name : str
        The requested public name.

    Returns
    -------
    _LazyExport
        The defining module's class, function, constant, or type alias.

    Raises
    ------
    AttributeError
        If the name is not exported by this package.
    """
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value: _LazyExport = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include deferred public exports in module introspection.

    Returns
    -------
    list[str]
        Sorted module attributes and public names.
    """
    return sorted(set(globals()) | set(__all__))


__all__ = [
    # core.algebras
    "MarkovAlgebra",
    "MARKOV",
    # morphisms
    "StochasticMorphism",
    "CategoricalMorphism",
    "stochastic",
    # families
    "DiscretizedNormal",
    "DiscretizedLogitNormal",
    "DiscretizedBeta",
    "DiscretizedTruncatedNormal",
    # transforms
    "ConditionedMorphism",
    "condition",
    "MixtureMorphism",
    "mix",
    "FactoredMorphism",
    "factor",
    "NormalizedMorphism",
    "normalize",
    # queries
    "prob",
    "marginal_prob",
    "expectation",
    # giry
    "GiryMonad",
    "FinStoch",
    # categories
    "Category",
    "AtomicCategory",
    "SlashCategory",
    "ProductCategory",
    "UnitCategory",
    "ModalCategory",
    "BUILTIN_CONSTRUCTOR_NAMES",
    "CategorySystem",
    # semiring
    "ChartSemiring",
    "LogProbSemiring",
    "ViterbiSemiring",
    "BooleanSemiring",
    "CountingSemiring",
    "LOG_PROB",
    "VITERBI",
    "BOOLEAN",
    "COUNTING",
    "CHART_SEMIRINGS",
    "GODEL",
    "GodelSemiring",
    "MarkovSemiring",
    "SUM_PRODUCT",
    "TROPICAL",
    "TropicalSemiring",
    "chart_semiring",
    # schema
    "RuleSchema",
    "UnionSchema",
    "WeightedSchema",
    "BinaryRuleSchema",
    "UnaryRuleSchema",
    "ForwardApplication",
    "BackwardApplication",
    "ForwardComposition",
    "BackwardComposition",
    "ForwardCrossedComposition",
    "BackwardCrossedComposition",
    "CommutativeForwardApplication",
    "CommutativeBackwardApplication",
    "TensorIntroduction",
    "LeftUnitElimination",
    "RightUnitElimination",
    "ModalApplication",
    "RightLifting",
    "LeftLifting",
    "LeftProjection",
    "RightProjection",
    "UnitCoercion",
    "ModalInjection",
    "ModalProjection",
    "GeneralizedComposition",
    "PatternBinarySchema",
    "PatternUnarySchema",
    "EVALUATION",
    "HARMONIC_COMPOSITION",
    "CROSSED_COMPOSITION",
    "COMMUTATIVE_EVALUATION",
    "ADJUNCTION_UNITS",
    "TENSOR_INTRODUCTION",
    "TENSOR_PROJECTION",
    "UNIT_INTRODUCTION",
    "UNIT_ELIMINATION",
    "MODAL_INTRODUCTION",
    "MODAL_ELIMINATION",
    "MODAL_APPLICATION",
    "generalized_composition",
    "CCG",
    "LAMBEK",
    "NL",
    "LP",
    "SCHEMA_REGISTRY",
    "schema_presentation",
    # rules
    "RuleSystem",
    "ccg_rules",
    "lambek_rules",
    "custom_rules",
    # span
    "LexicalAxiom",
    "SpanChart",
    "SpanGrammar",
    "SpanRefused",
    "SpanRule",
    "SpanWork",
    "span_grammar",
    "span_inside",
    "span_recognize",
    "BinarySpanDeduction",
    "UnarySpanDeduction",
    "SpanGoal",
    "CKYSchedule",
    # parsers
    "ChartParser",
    # ccg
    "CCGParser",
    # lambek
    "LambekParser",
    # inside
    "InsideAlgorithm",
    # agenda
    "Item",
    "Wildcard",
    "Computed",
    "make_wildcard",
    "Pattern",
    "Bindings",
    "Completion",
    "InferenceRule",
    "instantiate",
    "match",
    "Chart",
    "HashChart",
    "ChartReveal",
    "ChartView",
    "CorpusChart",
    "Agenda",
    "ReportsWork",
    "COMPONENT_FIELDS",
    "FIFOAgenda",
    "LIFOAgenda",
    "PriorityQueueAgenda",
    "AgendaResult",
    "run_agenda",
    "DeductionSystem",
    "cky_agenda",
    "earley_agenda",
    "viterbi_agenda",
    "astar_agenda",
    "knuth_agenda",
    "depth_first_agenda",
    "semi_naive_agenda",
    # productions
    "Production",
    "ProductionGroup",
    "ProductionKey",
    "ProductionWeights",
    # indexed
    "ChartWork",
    "IndexedChart",
    "JoinStep",
    "RuleJoinPlan",
    "index_variables",
    "join_plans",
    "join_order",
    "index_variables_of",
    "generic_joinable",
    "flat_pattern",
    "TrieNode",
    "side_condition_holds",
    # joins
    "AGMBound",
    "Atom",
    "BodyQuery",
    "ELIMINATION_LAWS",
    "ELIMINATION_WORK",
    "ENUMERATION_LAWS",
    "Elimination",
    "EliminationStep",
    "GENERIC_JOIN_WORK",
    "JoinCounter",
    "JoinRefusal",
    "JoinRefused",
    "JoinWork",
    "Relation",
    "agm_bound",
    "body_query",
    "eliminate",
    "elimination_order",
    "enumerate_aggregate",
    "generic_join",
    "relations",
    # planning
    "Alternative",
    "Evaluation",
    "MeasureCertificate",
    "MeasureComponent",
    "Plan",
    "PlanRecord",
    "PlanRefusal",
    "PlanRefused",
    "RECOMPUTED_TWO_PASS_WORK",
    "TWO_PASS_LAWS",
    "TWO_PASS_WORK",
    "acyclicity_certificate",
    "rule_joins",
    "with_requested_evidence",
    "RuleJoin",
    "plan",
    "FOREST_ALGORITHM",
    "CYCLIC_WORK",
    "CYCLIC_ALGORITHM",
    "NEWTON_ALGORITHM",
    "NEWTON_MEASURES",
    "NEWTON_WORK",
    "SPAN_ALGORITHM",
    "SPAN_MEASURES",
    "SPAN_RECOGNITION_ALGORITHM",
    "SPAN_RECOGNITION_WORK",
    "SPAN_WORK",
    "EVALUATION_MEASURES",
    "CYCLIC_MEASURES",
    "FOREST_WORK",
    "TWO_PASS_ALGORITHM",
    # forest
    "DerivationForest",
    "ForestEdge",
    "ForestRefusal",
    "ForestRefused",
    "build_forest",
    "edge_weight",
    "encoder_interpretation",
    "expected_embedding",
    "fold_derivations",
    "fold_derivations_many",
    "forest_fold",
    "forest_folds",
    "nonlinear_fold",
    # recursion
    "Component",
    "CyclicRefusal",
    "CyclicRefused",
    "CyclicWork",
    "Side",
    "components",
    "solve",
    "Divergent",
    "NewtonComponent",
    "PolynomialSolution",
    "solve_polynomial",
    # tries
    "Trie",
    "TrieCounter",
    "descend",
    "insert",
    "intersect",
    # effect_lifts
    "class_directed_lifts",
    "make_swap_schema",
    "swap_rule_set",
    "lift_rule_set",
]

if TYPE_CHECKING:
    from quivers.stochastic.indexed import (
        bound_variables,
        guard_holds,
        views_match,
    )

__all__ += [
    "bound_variables",
    "guard_holds",
    "views_match",
]
