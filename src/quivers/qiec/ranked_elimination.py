"""Bind a checked ranked address projection to its finite tabulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

from quivers.qiec.finite_elimination import (
    FiniteAlgebra,
    FiniteAlgebraLawError,
    FiniteAlgebraProof,
    FiniteSourceEliminationResult,
    FiniteSourceFactor,
    RankedWeightedAddressEvidence,
    _ranked_weighted_address_evidence,
    _tables,
    eliminate_finite_source,
)
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.laws import (
    FiniteLawCounterexample,
    FiniteLawLimit,
    FiniteLawUnsupported,
    FiniteValue,
    _validate_limit,
)
from quivers.qiec.module import QiecModule
from quivers.qiec.types import product_type


@dataclass(frozen=True, slots=True)
class FiniteFormalDualValue:
    """A checked constant and linear coefficient in a finite dual algebra.

    Parameters
    ----------
    base : FiniteAlgebraProof
        The declared finite base algebra and its checked law evidence.
    primal, tangent : FiniteValue
        The two components of the same eliminated value in the exact
        checked base carrier. The second is a formal coefficient of
        the extracted expression in its weights and terminal values.
    checks : int
        The additional operator-table entries and comparisons in this
        optional proof, separate from the executed tabulation.
    """

    base: FiniteAlgebraProof
    primal: FiniteValue
    tangent: FiniteValue
    checks: int


@dataclass(frozen=True, slots=True)
class RankedWeightedEliminationCheck:
    """The checked ranked source and its actual finite scalar tabulation.

    Parameters
    ----------
    addresses : RankedWeightedAddressEvidence
        The bound native static sites and ordered shot projection.
    tabulation : FiniteSourceEliminationResult
        The actual finite result, nominal algebra proof, and counted
        suffix and contraction work.
    max_checks, max_weighted_state_cells, fuel : int
        The operator proof limit, state-cell limit, and per-call step
        limit used by this observation.
    formal_dual : FiniteFormalDualValue or None
        The optional independently checked finite dual coefficient.
    max_formal_checks : int
        The separate cap for the optional dual operation check.
    """

    stage: ClassVar[Literal["ranked-weighted-state-tabulation"]] = (
        "ranked-weighted-state-tabulation"
    )
    addresses: RankedWeightedAddressEvidence
    tabulation: FiniteSourceEliminationResult
    max_checks: int
    max_weighted_state_cells: int
    fuel: int
    formal_dual: FiniteFormalDualValue | None
    max_formal_checks: int


def _formal_dual_value(
    module: QiecModule,
    lifted: FiniteAlgebraProof,
    value: FiniteValue,
    base: FiniteAlgebra,
    max_checks: int,
    fuel: int,
) -> FiniteFormalDualValue:
    """Check the actual finite operators against the square-zero formulas.

    Parameters
    ----------
    module : QiecModule
        The original source of the table's nominal operators.
    lifted : FiniteAlgebraProof
        The exact finite proof from the executed contraction.
    value : FiniteValue
        The executed carrier value to decompose.
    base : FiniteAlgebra
        The explicitly declared operations on each coefficient.
    max_checks : int
        Combined independent proof and extensional comparison cap.
    fuel : int
        Reference steps allowed per operator-table entry.

    Returns
    -------
    FiniteFormalDualValue
        The two typed coefficients and independent comparison work.

    Raises
    ------
    FiniteLawUnsupported
        If the nominal product type or lifted units differ.
    FiniteAlgebraLawError
        If an actual ordered pair is incompatible with a dual formula.
    FiniteLawLimit
        If the additional check limit is exhausted.
    RuntimeError
        If the table disagrees with its execution proof.
    """
    equalities = 2 * lifted.values**2 + 2
    remaining = max_checks - lifted.checks - equalities
    if remaining < 1:
        raise FiniteLawLimit(f"formal dual operation proof exceeds {max_checks} checks")
    ground = _tables(module, base, remaining, fuel)
    carrier = ground.proof.carrier
    if lifted.carrier != product_type(carrier, carrier):
        raise FiniteLawUnsupported(
            "formal dual reporting requires the exact doubled base carrier"
        )
    dual = _tables(module, lifted.algebra, lifted.checks, fuel)
    if dual.proof != lifted:
        raise RuntimeError("formal dual operator proof differs from executed algebra")
    zero, one = ground.values[ground.zero], ground.values[ground.one]
    if dual.values[dual.zero] != (zero, zero) or dual.values[dual.one] != (one, zero):
        raise FiniteLawUnsupported(
            "formal dual reporting requires the exact lifted zero and one"
        )

    index = {element: i for i, element in enumerate(ground.values)}
    coordinates = []
    for element in dual.values:
        assert isinstance(element, tuple) and len(element) == 2
        coordinates.append((index[element[0]], index[element[1]]))
    add, multiply = ground.add, ground.multiply
    for i, (p, t) in enumerate(coordinates):
        for j, (q, u) in enumerate(coordinates):
            arguments = (dual.values[i], dual.values[j])
            expected_sum = (ground.values[add[p][q]], ground.values[add[t][u]])
            actual_sum = dual.values[dual.add[i][j]]
            if actual_sum != expected_sum:
                raise FiniteAlgebraLawError(
                    "formal dual addition",
                    FiniteLawCounterexample(arguments, actual_sum, expected_sum),
                )
            expected_product = (
                ground.values[multiply[p][q]],
                ground.values[add[multiply[p][u]][multiply[t][q]]],
            )
            actual_product = dual.values[dual.multiply[i][j]]
            if actual_product != expected_product:
                raise FiniteAlgebraLawError(
                    "formal dual multiplication",
                    FiniteLawCounterexample(
                        arguments, actual_product, expected_product
                    ),
                )
    assert isinstance(value, tuple) and len(value) == 2
    return FiniteFormalDualValue(
        ground.proof,
        value[0],
        value[1],
        ground.proof.checks + lifted.checks + equalities,
    )


def check_ranked_weighted_elimination(
    module: QiecModule,
    computation: ComputationId,
    algebra: FiniteAlgebra,
    *,
    formal_base: FiniteAlgebra | None = None,
    max_checks: int = 65_536,
    max_weighted_state_cells: int = 65_536,
    max_formal_checks: int = 65_536,
    fuel: int = 65_536,
) -> RankedWeightedEliminationCheck:
    """Check and tabulate one closed nullary ranked weighted source factor.

    This check binds the same original nominal factor to its static
    address projection and to the regular finite source elimination
    entry point. The native address projection concerns the source
    trace. The tabulated result describes suffix sharing and finite
    arithmetic. A formal base explicitly requests a separate finite
    dual operation proof. Finite coefficients here give no Real JVP.

    Parameters
    ----------
    module : QiecModule
        The actual checked source containing the factor and its operators.
    computation : ComputationId
        The selected closed ranked factor.
    algebra : FiniteAlgebra
        The nominal addition and multiplication and their declared units.
    formal_base : FiniteAlgebra or None
        Require the executed algebra to implement the finite dual lift
        of this exact base carrier, and report its two coefficients.
    max_checks, max_weighted_state_cells : int
        Limits on finite operator proof work and weighted state cells.
    max_formal_checks : int
        The independent limit on the additional finite dual proof.
    fuel : int
        The reference step limit for each individual checked call.

    Returns
    -------
    RankedWeightedEliminationCheck
        Source scope, executed finite result, and counted work.

    Raises
    ------
    ValueError
        If a limit or a declaration is invalid.
    FiniteLawUnsupported
        If the checked source or its carrier is outside the fragment.
    FiniteLawLimit
        If a required proof, source table, or operator exceeds a limit.
    FiniteAlgebraLawError
        If an exact operator equation fails.
    RuntimeError
        If the executed stage or its algebra differs from the checked scope.
    """
    _validate_limit("max_checks", max_checks)
    _validate_limit("max_weighted_state_cells", max_weighted_state_cells)
    _validate_limit("max_formal_checks", max_formal_checks)
    _validate_limit("fuel", fuel)
    if not isinstance(algebra, FiniteAlgebra):
        raise FiniteLawUnsupported(
            "ranked elimination check needs one finite algebra for weights and answers"
        )
    if formal_base is not None and not isinstance(formal_base, FiniteAlgebra):
        raise FiniteLawUnsupported(
            "formal dual reporting needs a declared finite base algebra"
        )

    addresses = _ranked_weighted_address_evidence(module, computation, algebra)
    tabulation = eliminate_finite_source(
        module,
        algebra,
        (FiniteSourceFactor((), computation),),
        (),
        max_checks=max_checks,
        max_cells=1,
        max_source_cells=1,
        max_weighted_state_cells=max_weighted_state_cells,
        discharge_weighted_handlers=True,
        fuel=fuel,
    )
    if tabulation.weighted_chain_computations != (computation,):
        raise RuntimeError(
            "expected the selected ranked factor to use weighted chain tabulation"
        )
    formal = None
    if formal_base is not None:
        formal = _formal_dual_value(
            module,
            tabulation.result.proof,
            tabulation.result.factor.cells[0],
            formal_base,
            max_formal_checks,
            fuel,
        )
    return RankedWeightedEliminationCheck(
        addresses,
        tabulation,
        max_checks,
        max_weighted_state_cells,
        fuel,
        formal,
        max_formal_checks,
    )


__all__ = [
    "FiniteFormalDualValue",
    "RankedWeightedEliminationCheck",
    "check_ranked_weighted_elimination",
]
