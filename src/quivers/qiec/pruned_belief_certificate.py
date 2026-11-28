"""Checked posterior error reports for the production finite pruned schedule."""

from __future__ import annotations

from fractions import Fraction
from functools import cached_property
from hashlib import sha256
from typing import Literal, cast

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_VALUE
from quivers.core.algebras import MARKOV
from quivers.core.relations import (
    FiniteStringBeliefPlan,
    ProductiveEpsilonCycleError,
    RelationAccuracyError,
    RelationLimitError,
    certify_pruned_string_beliefs,
)
from quivers.core.relations.accuracy import (
    _RationalBudget,
    _UnsupportedAccuracyPrecision,
)
from quivers.core.relations.log_accuracy import _validate_decimal_settings
from quivers.qiec._models import QiecModel
from quivers.qiec.builtins import compute_handler
from quivers.qiec.canonical import tensor_type
from quivers.qiec.evaluator import ClauseContext, RuntimeAttachments
from quivers.qiec.execution import CoreRuntimeProvider, RuntimeValidator
from quivers.qiec.kinds import NAT
from quivers.qiec.module import QiecModule
from quivers.qiec.pruned_string_graph_runtime import (
    PrunedStringGraphRequest,
    PrunedStringGraphRuntimeProvider,
    _Report as _PrunedReport,
)
from quivers.qiec.relation_path_certificate import _EncodedRatio, _encode
from quivers.qiec.relation_runtime import _fixed_compute_definition
from quivers.qiec.relations import RelationWeightBindings
from quivers.qiec.types import (
    BOOL,
    INT,
    STRING,
    IndexLiteral,
    TypeApplication,
    TypeExpr,
    product_type,
)

type _Report = tuple[
    str,
    str,
    torch.Tensor,
    *_PrunedReport,
    tuple[_EncodedRatio, _EncodedRatio],
    torch.Tensor,
]
type _Unavailable = Literal[
    "accuracy_refused",
    "resource_limit",
    "unsupported_algebra",
    "unsupported_closure",
    "unsupported_precision",
]


class CertifiedPrunedStringGraphRequest(QiecModel):
    """Request a true marginal total variation bound on checked pruned beliefs.

    Parameters
    ----------
    query : PrunedStringGraphRequest
        The original checked graph, word axes, variable, and pruned schedule.
    total_variation_tolerance : tuple of int
        Exact nonnegative numerator and positive denominator of the
        requested total variation limit, at most one.
    max_conditional_cells : int
        Cumulative conditional probability entries over effective blankets.
    max_exact_work, max_exact_bits : int
        Verified rational arithmetic budget including the final goal check.
    decimal_precision, max_decimal_exponent, max_decimal_work : int
        Directed exponential resource limits for the returned log rows.
    """

    query: PrunedStringGraphRequest = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    total_variation_tolerance: tuple[int, int] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    max_conditional_cells: int
    max_exact_work: int
    max_exact_bits: int
    decimal_precision: int
    max_decimal_exponent: int
    max_decimal_work: int

    @dx.model_validator()
    def _validate_request(self) -> None:
        """Check the original query, rational tolerance, and report widths.

        Raises
        ------
        ValueError
            A query, tolerance, context, or bound is outside its declared type.
        """
        if type(self.query) is not PrunedStringGraphRequest:
            raise ValueError(
                "a belief certificate requires a checked pruned graph query"
            )
        largest = torch.iinfo(torch.int64).max
        ratio = self.total_variation_tolerance
        if (
            type(ratio) is not tuple
            or len(ratio) != 2
            or any(type(value) is not int for value in ratio)
            or not 0 <= ratio[0] <= ratio[1] <= largest
            or ratio[1] == 0
        ):
            raise ValueError(
                "total variation tolerance requires Int coordinates in [0, 1]"
            )
        limits = (
            self.max_conditional_cells,
            self.max_exact_work,
            self.max_exact_bits,
            self.max_decimal_work,
            self.query.config.max_sweeps,
        )
        if any(type(limit) is not int or not 0 <= limit <= largest for limit in limits):
            raise ValueError(
                "belief certificate work limits must be nonnegative Int values"
            )
        _validate_decimal_settings(self.decimal_precision, self.max_decimal_exponent)

    @property
    def handler_name(self) -> str:
        """Bind the exact graph, schedule, and metric goal to the handler.

        Returns
        -------
        str
            A foreign handler name with a stable certificate identity.
        """
        from quivers.qiec.serialization import dumps

        config = self.query.config
        identity = (
            self.query.handler_name,
            config.beam,
            config.max_sweeps,
            config.tolerance,
            config.damping,
            _encode(Fraction(*self.total_variation_tolerance)),
        )
        return (
            "__pruned_string_belief_certificate_"
            + sha256(dumps(identity).encode()).hexdigest()
        )

    @property
    def result_type(self) -> TypeExpr:
        """Give the typed schedule and rational error report.

        Returns
        -------
        TypeExpr
            Certificate status, diagnostic, schedule availability, pruned
            report, exact rational bound and influence, and verifier work.
        """
        pair = IndexLiteral(value=2, sort=NAT)
        work = IndexLiteral(value=5, sort=NAT)
        schedule = self.query.result_type
        assert isinstance(schedule, TypeApplication)
        fields = cast("tuple[TypeExpr, ...]", schedule.arguments)
        return product_type(
            STRING,
            STRING,
            BOOL,
            *fields,
            tensor_type(STRING, (pair, pair)),
            tensor_type(INT, (work,)),
        )


class CertifiedPrunedStringGraphRuntimeProvider:
    """Return the existing pruned report and verified true marginal error.

    Parameters
    ----------
    request : CertifiedPrunedStringGraphRequest
        The checked finite query, selected marginal, and accuracy target.
    parameters : RelationWeightBindings
        The original live owners used for the pruned run and certificate.
    """

    name = "certified-pruned-string-graphs"

    def __init__(
        self,
        request: CertifiedPrunedStringGraphRequest,
        parameters: RelationWeightBindings,
    ) -> None:
        self._request = request
        self._parameters = parameters
        self._handler_name = request.handler_name
        self._result_type = request.result_type

    @cached_property
    def _plan(self) -> FiniteStringBeliefPlan:
        """Compile the original pruned query with its declared finite axes.

        Returns
        -------
        FiniteStringBeliefPlan
            The same topology and live owners used by the ordinary provider.
        """
        query = self._request.query
        return query.config._plan(query.graph, self._parameters)

    def _unavailable(self, status: _Unavailable, reason: str) -> _Report:
        """Report a precisely typed certificate refusal.

        Parameters
        ----------
        status, reason : str
            The unavailable category and diagnostic.

        Returns
        -------
        tuple
            Certificate status and absent schedule, proof, and work fields.
        """
        schedule = PrunedStringGraphRuntimeProvider._report(
            self._request.query, None, None, unavailable_status=""
        )
        like = schedule[5]
        return (
            status,
            reason,
            like.new_tensor(False, dtype=torch.bool),
            *schedule,
            (_encode(None), _encode(None)),
            like.new_zeros(5, dtype=torch.int64),
        )

    def _evaluate(self, argument: object, _context: ClauseContext) -> _Report:
        """Run and verify the original finite pruned schedule.

        Parameters
        ----------
        argument : object
            Unit supplied by the checked Compute invocation.
        _context : ClauseContext
            The checked runtime's clause context.

        Returns
        -------
        tuple
            An exact rational result and the live beliefs it bounds when available.

        Raises
        ------
        TypeError
            The argument is outside Unit.
        """
        if argument is not None:
            raise TypeError("a pruned string belief certificate takes a unit argument")
        request = self._request
        query = request.query
        config = query.config
        try:
            plan = self._plan
            if any(factor.relation.algebra is not MARKOV for factor in plan._tables):
                return self._unavailable(
                    "unsupported_algebra",
                    "finite string belief certification requires Markov factors",
                )
            budget = _RationalBudget(request.max_exact_bits, request.max_exact_work)
            tolerance = budget.value(Fraction(*request.total_variation_tolerance))
            remaining = request.max_exact_work - budget.work - 1
            if remaining < 0:
                raise RelationLimitError(
                    "belief certificate exceeds max_exact_work on its goal check"
                )
            certified = certify_pruned_string_beliefs(
                plan,
                beam=config.beam,
                max_sweeps=config.max_sweeps,
                tolerance=config.tolerance,
                damping=config.damping,
                max_conditional_cells=request.max_conditional_cells,
                max_exact_work=remaining,
                max_exact_bits=request.max_exact_bits,
                decimal_precision=request.decimal_precision,
                max_decimal_exponent=request.max_decimal_exponent,
                max_decimal_work=request.max_decimal_work,
            )
            bound = certified.total_variation[query.variable]
            budget.work += certified.exact_work
            met = not budget.less(tolerance, bound)
        except RelationLimitError as error:
            return self._unavailable("resource_limit", str(error))
        except ProductiveEpsilonCycleError as error:
            return self._unavailable("unsupported_closure", str(error))
        except _UnsupportedAccuracyPrecision as error:
            return self._unavailable("unsupported_precision", str(error))
        except RelationAccuracyError as error:
            return self._unavailable("accuracy_refused", str(error))

        schedule = PrunedStringGraphRuntimeProvider._report(
            query, certified.result, None
        )
        like = schedule[5]
        counters = (
            certified.conditional_cells,
            certified.boundary_pairs,
            budget.work,
            max(budget.bits, certified.exact_bits),
            certified.decimal_work,
        )
        return (
            "certified" if met else "tolerance_unmet",
            ""
            if met
            else "the verified bound exceeds the requested total variation tolerance",
            like.new_tensor(True, dtype=torch.bool),
            *schedule,
            (_encode(bound), _encode(certified.maximum_influence)),
            like.new_tensor(counters, dtype=torch.int64),
        )

    def attach(self, module: QiecModule, attachments: RuntimeAttachments) -> None:
        """Attach only to the declared graph, schedule, and requested goal.

        Parameters
        ----------
        module : QiecModule
            The module containing the matching foreign Compute.
        attachments : RuntimeAttachments
            The current invocation's handler table.

        Raises
        ------
        ValueError
            The named handler is absent or ambiguous.
        TypeError
            The declaration has an incompatible Compute contract.
        """
        definition = _fixed_compute_definition(
            module, self._handler_name, self._result_type
        )
        validator = self.validator_for(self._result_type)
        assert validator is not None
        runtime = compute_handler(
            self._evaluate,
            effect=definition.effect,
            result_validator=validator,
            answer_type=definition.output_type,
            key=definition.name,
        )
        attachments.bind_handler(runtime.with_(definition=definition))

    def validator_for(self, type_: TypeExpr) -> RuntimeValidator | None:
        """Supply the exact checked certificate carrier validator.

        Parameters
        ----------
        type_ : TypeExpr
            The runtime carrier type.

        Returns
        -------
        RuntimeValidator or None
            The canonical validator if the requested type matches.
        """
        if type_ != self._result_type:
            return None
        return CoreRuntimeProvider().validator_for(type_)


__all__ = [
    "CertifiedPrunedStringGraphRequest",
    "CertifiedPrunedStringGraphRuntimeProvider",
]
