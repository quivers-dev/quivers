"""Theories of an object language: judgments, normalization, and equations.

The modules here read a binding signature's terms with the agenda engine:
a moded judgment's chart reading runs `quivers.stochastic.agenda`, and
normalization by evaluation and the equational theory are built on the
judgments. They form the layer above the engine, while the rest of
`quivers.structural` (signatures, binding, patterns, encoders, decoders,
losses) is the layer below it that the engine and the QIEC kernel import.
Keeping the two apart is what lets the kernel import
`quivers.structural.signature` without loading the engine it is a part of.

* `quivers.structural.theories.judgments`: moded judgments, their checkers,
  inference, and charts.
* `quivers.structural.theories.nbe`: normalization by evaluation.
* `quivers.structural.theories.theory`: a signature's checked equations and
  judgments.
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.structural.theories.judgments import (
        LOOKUP,
        VARIABLE,
        Atom,
        ContextPattern,
        ContextValue,
        CyclicTerm,
        Derivation,
        ExhaustedBudget,
        Failure,
        FailureReason,
        FailureStep,
        Goal,
        JudgmentArgument,
        JudgmentError,
        JudgmentFailure,
        JudgmentForm,
        JudgmentRule,
        JudgmentSystem,
        JudgmentUndecided,
        NoMatchingRule,
        OutsideFragment,
        TermClash,
        UnboundIndex,
        VariablePattern,
        build_atom,
        check_modes,
        UndeterminedOutput,
        numbered_reason,
        probability_weights,
        rule_from_text,
    )
    from quivers.structural.theories.nbe import (
        OPAQUE_TYPE,
        FunctionStructure,
        MonadStructure,
        NormalizationError,
        Normalizer,
        Pending,
        ProductStructure,
        Residual,
        Returned,
        SemanticFunction,
        SemanticPair,
        TypeDirectedStructure,
        attach_types,
        recognize,
    )
    from quivers.structural.theories.theory import SignatureTheory

__all__ = [
    "LOOKUP",
    "VARIABLE",
    "Atom",
    "ContextPattern",
    "ContextValue",
    "CyclicTerm",
    "Derivation",
    "ExhaustedBudget",
    "Failure",
    "FailureReason",
    "FailureStep",
    "Goal",
    "JudgmentArgument",
    "JudgmentError",
    "JudgmentFailure",
    "JudgmentForm",
    "JudgmentRule",
    "JudgmentSystem",
    "JudgmentUndecided",
    "NoMatchingRule",
    "OutsideFragment",
    "TermClash",
    "UnboundIndex",
    "VariablePattern",
    "build_atom",
    "check_modes",
    "UndeterminedOutput",
    "numbered_reason",
    "probability_weights",
    "rule_from_text",
    "OPAQUE_TYPE",
    "FunctionStructure",
    "MonadStructure",
    "NormalizationError",
    "Normalizer",
    "Pending",
    "ProductStructure",
    "Residual",
    "Returned",
    "SemanticFunction",
    "SemanticPair",
    "TypeDirectedStructure",
    "attach_types",
    "recognize",
    "SignatureTheory",
]

__getattr__, __dir__ = lazy_package(__name__)
