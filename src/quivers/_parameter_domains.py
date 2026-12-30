"""Membership of a distribution's parameters in the sets their records name.

A family's record states one constraint per parameter. This module evaluates
that statement at numbers, for the checker's literals and for both runtimes,
so a value either names a law everywhere or is refused everywhere.

A set of numbers is a proposition of `quivers.qiec.propositions` and is
evaluated by the core's own primitives, at every entry of a tensor. A set of
vectors or matrices is a property of the tensor as a whole: the probability
simplex, whose sum is compared with one within the rounding of the run
(`quivers._simplex`), and the matrix sets, whose symmetry is compared within
a rounding tolerance and whose definiteness is that of their Cholesky
factorization.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from functools import cache
from types import MappingProxyType

import torch
from torch._C._functorch import is_functorch_wrapped_tensor
from torch.distributions import constraints

from quivers._domain_errors import ParameterDomainError
from quivers._positions import (
    anywhere,
    demand,
    depends_on_position,
    mapped_interval,
    reject_unless,
)
from quivers._simplex import SIMPLEX_DESCRIPTIONS, SIMPLEX_SETS, demand_simplex
from quivers._values import ValueModel
from quivers.continuous._complex import (
    ComplexConstraint,
    complex_lower_cholesky,
    complex_symmetric,
    hermitian_positive_definite,
)
from quivers.continuous.param_transforms import (
    category_logits,
    record_check,
    recorded_checks,
)
from quivers.core.exact import RationalTensor
from quivers.qiec.families import ParameterConstraint
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.primitives import IMPLEMENTATIONS
from quivers.qiec.propositions import (
    NAMED_CONDITIONS,
    NAMED_SUPPORTS,
    SupportProposition,
)
from quivers.qiec.terms import LiteralValue, Local, PrimitiveApplication, Value, Var
from quivers.qiec.types import INT

type Predicate = Callable[[torch.Tensor], torch.Tensor]
"""A Boolean tensor of a value: one truth per entry, or one per matrix."""

STRUCTURED_SETS: Mapping[str, constraints.Constraint] = MappingProxyType(
    {
        "lower_cholesky": constraints.lower_cholesky,
        "positive_definite": constraints.positive_definite,
        "complex_lower_cholesky": complex_lower_cholesky,
        "complex_symmetric": complex_symmetric,
        "hermitian_positive_definite": hermitian_positive_definite,
    }
)
"""The sets of matrices, each decided on a value's last two axes."""

IMPLIED_CONSTRAINTS: Mapping[str, tuple[constraints.Constraint, ...]] = (
    MappingProxyType(
        {
            "real": (constraints.real, constraints.real_vector),
            "positive": (constraints.positive, constraints.real),
            "nonnegative": (constraints.nonnegative, constraints.real),
            "unit_interval": (constraints.unit_interval,),
            "unit_interval_open": (constraints.unit_interval,),
            "unit_interval_half_open": (constraints.unit_interval,),
            "unit_interval_open_left": (constraints.unit_interval,),
            "simplex": (constraints.simplex,),
            "simplex_open": (constraints.simplex,),
            "category_logits": (constraints.real_vector, category_logits),
            "lower_cholesky": (constraints.lower_cholesky,),
            "positive_definite": (constraints.positive_definite,),
        }
    )
)
"""The constraints of `torch.distributions` every member of each set satisfies."""

DESCRIPTIONS: Mapping[str, str] = MappingProxyType(
    {
        "real": "a finite real number",
        "extended_real": "a real number or an infinity",
        "positive": "a finite positive real number",
        "extended_positive": "a positive real number or positive infinity",
        "nonnegative": "a finite nonnegative real number",
        "extended_nonnegative": "a nonnegative real number or positive infinity",
        "unit_interval": "a number from zero to one",
        "unit_interval_open": "a number strictly between zero and one",
        "unit_interval_half_open": "a number from zero up to but not including one",
        "unit_interval_open_left": "a number above zero and at most one",
        "complex": "a finite complex number",
        "integer": "an integer",
        "nonnegative_integer": "a nonnegative integer",
        "boolean": "a Boolean",
        **SIMPLEX_DESCRIPTIONS,
        "category_logits": "a vector with a finite maximum",
        "lower_cholesky": "a lower triangular matrix with a positive diagonal",
        "positive_definite": "a symmetric positive definite matrix",
        "complex_lower_cholesky": (
            "a complex lower triangular matrix with a real positive diagonal"
        ),
        "complex_symmetric": "a complex symmetric matrix",
        "hermitian_positive_definite": "a Hermitian positive definite matrix",
    }
)
"""What a member of each set is, for a diagnostic."""


class ParameterDomain(ValueModel):
    """The set one parameter of a family lies in, by name.

    Parameters
    ----------
    family : str
        The family.
    parameter : str
        The parameter.
    constraint : ParameterConstraint
        The constraint the family's record states on it.
    """

    family: str
    parameter: str
    constraint: ParameterConstraint


def _evaluated(
    term: Value, variables: tuple[Local, ...]
) -> Callable[..., torch.Tensor] | torch.Tensor:
    """The torch function a term of some variables denotes, or its constant.

    Parameters
    ----------
    term : Value
        A term of literals, applications of primitives, and the variables.
    variables : tuple[Local, ...]
        The variables, in the order the function takes them.

    Returns
    -------
    Callable[..., torch.Tensor] | torch.Tensor
        The function of the variables, or the value of a closed term.

    Raises
    ------
    TypeError
        If the term has another variable or another form.
    """
    if isinstance(term, LiteralValue):
        return torch.tensor(
            term.value, dtype=torch.float64 if isinstance(term.value, float) else None
        )
    if isinstance(term, Var) and term.local in variables:
        position = variables.index(term.local)
        return lambda *values: values[position]
    if not isinstance(term, PrimitiveApplication):
        raise TypeError(f"a named set is no function of {type(term).__name__}")
    numbers = NumberDomain.default()
    primitive = IMPLEMENTATIONS[term.name]
    parts = [_evaluated(argument, variables) for argument in term.arguments]
    if all(isinstance(part, torch.Tensor) for part in parts):
        return primitive(numbers, *parts)
    return lambda *values: primitive(
        numbers,
        *(part if isinstance(part, torch.Tensor) else part(*values) for part in parts),
    )


def evaluated(term: Value) -> torch.Tensor:
    """The number a closed term of literals and primitives denotes.

    Parameters
    ----------
    term : Value
        The term.

    Returns
    -------
    torch.Tensor
        Its value, a real one in double precision.

    Raises
    ------
    TypeError
        If the term has a variable or another form.
    """
    value = _evaluated(term, ())
    if not isinstance(value, torch.Tensor):
        raise TypeError("a closed term denotes one number")
    return value


@cache
def entrywise(constraint: str) -> Predicate:
    """The entries of a tensor that lie in a named set of numbers.

    Parameters
    ----------
    constraint : str
        A name of `NAMED_SUPPORTS`.

    Returns
    -------
    Predicate
        One truth per entry.

    Raises
    ------
    KeyError
        If no set of numbers has the name.
    """
    proposition: SupportProposition = NAMED_SUPPORTS[constraint]
    holds = _evaluated(proposition.holds, (proposition.value,))
    integral = proposition.value.type == INT

    def predicate(entries: torch.Tensor) -> torch.Tensor:
        """Decide membership at every entry.

        Parameters
        ----------
        entries : torch.Tensor
            The value.

        Returns
        -------
        torch.Tensor
            Whether each entry is a member.
        """
        member = (
            holds.expand(entries.shape)
            if isinstance(holds, torch.Tensor)
            else holds(entries)
        )
        if integral and entries.is_floating_point():
            # A packed integer is held as a float, and is one only when whole.
            return member & torch.isfinite(entries) & (entries == entries.floor())
        return member

    return predicate


def _refusal(
    family: str,
    parameter: str,
    constraint: str,
    value: torch.Tensor,
    member: torch.Tensor,
) -> ParameterDomainError:
    """The refusal of a parameter outside its set.

    Parameters
    ----------
    family : str
        The family.
    parameter : str
        The parameter.
    constraint : str
        The set.
    value : torch.Tensor
        The parameter's value.
    member : torch.Tensor
        Whether each entry, or each matrix, is a member.

    Returns
    -------
    ParameterDomainError
        The error, naming the first value refused.
    """
    message = f"{family} {parameter} must be {DESCRIPTIONS[constraint]}"
    if depends_on_position(value) or depends_on_position(member):
        return ParameterDomainError(message)
    refused = value.detach().reshape(-1, *value.shape[member.dim() :])[
        int((~member).reshape(-1).to(torch.int8).argmax())
    ]
    return ParameterDomainError(f"{message}, not {refused.tolist()}")


_INTERVALS = frozenset(
    {
        "real",
        "extended_real",
        "positive",
        "extended_positive",
        "nonnegative",
        "extended_nonnegative",
        "unit_interval",
        "unit_interval_open",
        "unit_interval_half_open",
        "unit_interval_open_left",
    }
)
"""Supports for which membership of both extrema implies membership throughout."""


def _finite(entries: torch.Tensor) -> bool:
    """Certify finiteness in one pass.

    Parameters
    ----------
    entries : torch.Tensor
        A contiguous batch of real numbers on the CPU.

    Returns
    -------
    bool
        A finite sum rules out both NaN and either infinity. Finite
        entries can overflow the sum, so a nonfinite sum only asks
        for the ordinary check.
    """
    return math.isfinite(entries.sum().item())


def _positive_finite(entries: torch.Tensor) -> bool:
    """Check the open positive half-line without constructing a mask.

    Parameters
    ----------
    entries : torch.Tensor
        A contiguous batch of real numbers on the CPU.

    Returns
    -------
    bool
        Whether the minimum is positive and the maximum finite.
        Both reductions propagate NaNs.
    """
    return entries.amin().item() > 0 and math.isfinite(entries.amax().item())


_CERTIFICATES = {"real": _finite, "positive": _positive_finite}


def constraint_event_dim(constraint: str) -> int:
    """The number of trailing axes that hold one point of a set.

    Parameters
    ----------
    constraint : str
        The set, as `demand_parameter` takes it.

    Returns
    -------
    int
        Two for a set of matrices, one for a set of vectors, zero for a set
        of numbers.
    """
    if constraint in STRUCTURED_SETS:
        return STRUCTURED_SETS[constraint].event_dim
    if constraint in SIMPLEX_SETS:
        return constraints.simplex.event_dim
    if constraint == "category_logits":
        return category_logits.event_dim
    return 0


def demand_parameter(
    value: torch.Tensor,
    family: str,
    parameter: str,
    constraint: str,
    precision: torch.dtype | None = None,
    *,
    rejects: bool = False,
) -> None:
    """Refuse a parameter outside the set its family's record names.

    Parameters
    ----------
    value : torch.Tensor
        The parameter, with any batch axes leading.
    family : str
        The family, for the diagnostic.
    parameter : str
        The parameter, for the diagnostic.
    constraint : str
        The set: a name of `NAMED_SUPPORTS` or `STRUCTURED_SETS`, or
        one of `SIMPLEX_SETS` or ``"category_logits"``.
    precision : torch.dtype or None
        The floating dtype a simplex point was computed in, when a caller
        has since widened it; ``None`` reads the value's own dtype.
    rejects : bool
        Whether a value outside the set marks the position it was computed
        at as one of zero density, as a sampler reads it.

    Raises
    ------
    ParameterDomainError
        If the value is outside the set.
    KeyError
        If no set has the name.
    """
    if constraint in SIMPLEX_SETS:
        demand_simplex(value, family, parameter, precision, constraint)
        return
    if constraint == "category_logits":
        # A finite maximum allows impossible categories (-inf), but a NaN,
        # positive infinity or a row with no finite log weight has no law.
        if not value.ndim or value.shape[-1] == 0:
            raise ParameterDomainError(
                f"{family} {parameter} needs a nonempty trailing axis"
            )
        with torch.no_grad():
            member = category_logits.check(value)
    elif constraint in STRUCTURED_SETS:
        with torch.no_grad():
            whole = (
                value.to(torch.float64) if isinstance(value, RationalTensor) else value
            )
            domain = STRUCTURED_SETS[constraint]
            if isinstance(domain, ComplexConstraint) and not whole.is_complex():
                # The complex families promote real matrix parameters before
                # checking them. Apply the same embedding to literal matrices.
                whole = whole.to(torch.promote_types(whole.dtype, torch.complex64))
            member = domain.check(whole)
    else:
        with torch.no_grad():
            predicate = entrywise(constraint)
            if constraint in _INTERVALS and mapped_interval(
                value, predicate, _CERTIFICATES.get(constraint)
            ):
                return
            member = predicate(value)
    (reject_unless if rejects else demand)(
        member, lambda: _refusal(family, parameter, constraint, value, member)
    )


def demand_parameters(
    family: str,
    constraints: Iterable[tuple[str, str]],
    conditions: Iterable[str],
    arguments: Mapping[str, object],
) -> None:
    """Refuse every numeric argument outside the set its parameter's record names.

    The torch constraints each check implies are recorded, so a law built
    from the arguments while `recorded_checks` is open need not repeat them.

    Parameters
    ----------
    family : str
        The family.
    constraints : Iterable[tuple[str, str]]
        Each parameter's name and its constraint.
    conditions : Iterable[str]
        The conditions the family's record states on several parameters.
    arguments : Mapping[str, object]
        The arguments given, by parameter name.

    Raises
    ------
    ValueError
        If an argument is outside its parameter's set, or the arguments
        fail a condition whose parameters are all given.
    """
    for name, constraint in constraints:
        value = arguments.get(name)
        if isinstance(value, torch.Tensor) and is_numeric(constraint):
            demand_parameter(value, family, name, constraint)
            for implied in IMPLIED_CONSTRAINTS.get(constraint, ()):
                record_check(value, implied)
    for condition in conditions:
        related = [arguments.get(name) for name in CONDITION_PARAMETERS[condition]]
        given = tuple(value for value in related if isinstance(value, torch.Tensor))
        if len(given) == len(related):
            demand_condition(family, condition, given)


def demand_scored(
    family: str,
    constraints: tuple[tuple[str, str], ...],
    conditions: tuple[str, ...],
    proved: tuple[tuple[str, str], ...],
    arguments: Mapping[str, torch.Tensor],
    score: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """Score a law, refusing what `demand_parameters` refuses of its arguments.

    A finite density proves some parameters of some laws to be in their sets
    (`quivers.continuous.family_spec.density_proves`). Those are checked only
    when the density leaves them open: when it is infinite or NaN, when it
    reads no entry, or when it varies along a mapped axis and so has no one
    truth value. Whatever else scoring refuses, an argument outside its set is
    refused before it, with the first such parameter named.

    Parameters
    ----------
    family : str
        The family.
    constraints : tuple[tuple[str, str], ...]
        Each parameter's name and its constraint.
    conditions : tuple[str, ...]
        The conditions the family's record states on several parameters.
    proved : tuple[tuple[str, str], ...]
        The members of ``constraints`` a finite density proves.
    arguments : Mapping[str, torch.Tensor]
        The arguments given, by parameter name.
    score : Callable[[], torch.Tensor]
        Builds the law from the arguments and scores its point. Its checks of
        the arguments are recorded as made.

    Returns
    -------
    torch.Tensor
        The density.

    Raises
    ------
    ValueError
        If an argument is outside its parameter's set, the arguments fail a
        condition, or the law cannot score the point.
    """
    if not proved or any(map(is_functorch_wrapped_tensor, arguments.values())):
        with recorded_checks():
            demand_parameters(family, constraints, conditions, arguments)
            return score()
    try:
        with recorded_checks():
            if len(proved) < len(constraints) or conditions:
                rest = tuple(item for item in constraints if item not in proved)
                demand_parameters(family, rest, conditions, arguments)
            for name, constraint in proved:
                for implied in IMPLIED_CONSTRAINTS.get(constraint, ()):
                    record_check(arguments[name], implied)
            density = score()
    except Exception:
        demand_parameters(family, constraints, conditions, arguments)
        raise
    # A sum with an infinite or NaN term is not finite. One that overflows
    # leaves the parameters to their own checks, which members pass.
    if (
        density.numel() == 0
        or is_functorch_wrapped_tensor(density)
        or not bool(torch.isfinite(density.detach().sum()))
    ):
        demand_parameters(family, proved, (), arguments)
    return density


def _low_rank_covariance(factor: torch.Tensor, diagonal: torch.Tensor) -> torch.Tensor:
    """Whether ``W W^T + diag(d)`` is positive definite, for a nonnegative ``d``.

    Parameters
    ----------
    factor : torch.Tensor
        ``W``, ``(*batch, n, rank)``.
    diagonal : torch.Tensor
        ``d``, ``(*batch, n)``.

    Returns
    -------
    torch.Tensor
        One truth per matrix. A positive diagonal alone makes the sum
        positive definite, so the sum is factored only beside a zero.
    """
    positive = (diagonal > 0).all(-1)
    if not anywhere(~positive):
        return positive
    covariance = factor @ factor.mT + torch.diag_embed(diagonal)
    return positive | (torch.linalg.cholesky_ex(covariance).info == 0)


CONDITION_DESCRIPTIONS: Mapping[str, str] = MappingProxyType(
    {
        "increasing_endpoints": "low must be below high",
        "nondecreasing_endpoints": "low must be at most high",
        "low_rank_covariance": (
            "cov_factor @ cov_factor.T + diag(cov_diag) must be positive definite"
        ),
    }
)
"""What each condition on several parameters requires, for a diagnostic."""

CONDITION_PARAMETERS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        **{
            name: tuple(local.name for local in proposition.parameters)
            for name, proposition in NAMED_CONDITIONS.items()
        },
        "low_rank_covariance": ("cov_factor", "cov_diag"),
    }
)
"""The parameters each condition relates, in the order its check takes them."""


@cache
def _condition(name: str) -> Callable[..., torch.Tensor]:
    """The check of a condition on several parameters.

    Parameters
    ----------
    name : str
        The condition.

    Returns
    -------
    Callable[..., torch.Tensor]
        One truth per entry, or per matrix, of the parameters broadcast.

    Raises
    ------
    KeyError
        If no condition has the name.
    TypeError
        If the condition's proposition mentions no parameter.
    """
    if name == "low_rank_covariance":
        return _low_rank_covariance
    proposition = NAMED_CONDITIONS[name]
    holds = _evaluated(proposition.holds, proposition.parameters)
    if isinstance(holds, torch.Tensor):
        raise TypeError(f"the condition {name!r} mentions no parameter")
    return holds


def demand_condition(
    family: str,
    condition: str,
    values: tuple[torch.Tensor, ...],
    *,
    rejects: bool = False,
) -> None:
    """Refuse parameters that together name no law of their family.

    Parameters
    ----------
    family : str
        The family, for the diagnostic.
    condition : str
        A name of `CONDITION_PARAMETERS`.
    values : tuple[torch.Tensor, ...]
        The parameters it relates, in that table's order, whose batch axes
        broadcast.
    rejects : bool
        Whether a failure marks the position the values were computed at as
        one of zero density, as a sampler reads it.

    Raises
    ------
    ParameterDomainError
        If the condition fails.
    KeyError
        If no condition has the name.
    """
    with torch.no_grad():
        holds = _condition(condition)(*values)
    (reject_unless if rejects else demand)(
        holds,
        lambda: ParameterDomainError(f"{family} {CONDITION_DESCRIPTIONS[condition]}"),
    )


def is_numeric(constraint: str) -> bool:
    """Whether a constraint names a set of numbers, vectors or matrices.

    Parameters
    ----------
    constraint : str
        A parameter's constraint.

    Returns
    -------
    bool
        False for the constraint of a parameter that takes a law, a
        bijection, or an atom's value.
    """
    return constraint in DESCRIPTIONS


__all__: list[str] = []
