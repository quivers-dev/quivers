"""Semirings as theory parameters of deductions.

``std.semiring`` declares the semiring theories (``Semiring``,
``ClosedSemiring``, ``OmegaContinuousSemiring``) and the shipped
instances. A ``semiring`` declaration names an instance realized by an
algebra of `quivers.core.algebras`, checked against its theory's laws
(`check_instance`); a deduction header names the instance it runs in, or
the theory it is generic over (`deduction_semiring`); a deduction whose
rules may derive an item from itself needs a semiring whose theory
guarantees the fixpoint (`require_convergence`). The free instance of a
deduction is its derivation forest, computed once and specialized to any
instance along the unique homomorphism (`free_chart`, `specialize`).
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.dsl.semirings.convergence import (
        RulePattern,
        STOP_OPTION,
        cycle_reason,
        require_convergence,
        rule_patterns,
        unifiable,
    )
    from quivers.dsl.semirings.free import (
        AlgebraHomomorphism,
        FreeChart,
        FreeEdge,
        FreeHomomorphism,
        Generator,
        Homomorphism,
        MAX_MONOMIALS,
        ModelHomomorphism,
        Monomial,
        Polynomial,
        ProductHomomorphism,
        chart_inputs,
        evaluate,
        free_chart,
        goal_value,
        homomorphism,
        joint,
        polynomial,
        product,
        same_rules,
        specialize,
    )
    from quivers.dsl.semirings.instances import (
        ALGEBRAS,
        CARRIERS,
        CUT_OPTION,
        DeductionSemiringChoice,
        LOG_SEMIRING,
        SemiringError,
        declared_instances,
        deduction_semiring,
        kernel_of,
        refuse_option,
    )
    from quivers.dsl.semirings.laws import (
        CATALOGUE,
        CLOSED_THEORY,
        CONVERGENT_THEORIES,
        CheckedSemiring,
        LawRecord,
        MAX_ASSIGNMENTS,
        OMEGA_CONTINUOUS_THEORY,
        SEMIRING_THEORY,
        SPREAD,
        STANDARD_MODULE,
        check_instance,
        convergent,
    )

__all__ = [
    "ALGEBRAS",
    "AlgebraHomomorphism",
    "CARRIERS",
    "CATALOGUE",
    "CLOSED_THEORY",
    "CONVERGENT_THEORIES",
    "CUT_OPTION",
    "CheckedSemiring",
    "DeductionSemiringChoice",
    "FreeChart",
    "FreeEdge",
    "FreeHomomorphism",
    "Generator",
    "Homomorphism",
    "LOG_SEMIRING",
    "LawRecord",
    "MAX_ASSIGNMENTS",
    "MAX_MONOMIALS",
    "ModelHomomorphism",
    "Monomial",
    "OMEGA_CONTINUOUS_THEORY",
    "Polynomial",
    "ProductHomomorphism",
    "RulePattern",
    "SEMIRING_THEORY",
    "SPREAD",
    "STANDARD_MODULE",
    "STOP_OPTION",
    "SemiringError",
    "chart_inputs",
    "check_instance",
    "convergent",
    "cycle_reason",
    "declared_instances",
    "deduction_semiring",
    "evaluate",
    "free_chart",
    "goal_value",
    "homomorphism",
    "joint",
    "kernel_of",
    "polynomial",
    "product",
    "refuse_option",
    "require_convergence",
    "rule_patterns",
    "same_rules",
    "specialize",
    "unifiable",
]

if TYPE_CHECKING:
    from quivers.dsl.semirings.convergence import (
        structural_heads,
    )

__all__ += [
    "structural_heads",
]


__getattr__, __dir__ = lazy_package(__name__)
