r"""Proximal operators and the non-smooth terms that declare them.

A term of a log joint is *smooth* when its negative log density is
differentiable in its value on the whole of its support. A distribution
family whose density is not (the [Laplace distribution]
(https://en.wikipedia.org/wiki/Laplace_distribution)'s kink at its location,
a uniform's walls) declares it here, keyed by its `torch.distributions` class
as the class declares its `support`. A declaration splits the term's
negative log density at value :math:`x` and fixed parameters :math:`\phi` as

.. math::

    -\log p(x \mid \phi) = h(x; \phi) + g(x; \phi),

with :math:`h` differentiable and :math:`g` convex and lower semicontinuous
with a computable [proximal operator]
(https://en.wikipedia.org/wiki/Proximal_operator)

.. math::

    \operatorname{prox}_{t g}(v) = \arg\min_x\; g(x) + \frac{1}{2t}\lVert x - v\rVert^2 .

The declaration returns the pair :math:`(g, \operatorname{prox}_{t g})` as a
`ProximalTerm` at the parameters of one run. A family declared non-smooth
without an operator (`ProximalDeclaration.term` is ``None``) makes every
estimator that relies on smoothness refuse a program that uses it on a latent,
with the declared reason.

The operators are the standard ones (Parikh and Boyd, *Proximal Algorithms*,
2014, ch. 6): soft thresholding for :math:`\ell_1`, block soft thresholding
for the group norm :math:`\ell_{2}` of each group (so that independent groups
give the mixed norm :math:`\ell_{2,1}`), projection onto an interval for box
and nonnegativity constraints, and their compositions with a linear term.
Every operator acts elementwise or per group on whole tensors, so batches of
parameters broadcast.
"""

from __future__ import annotations

from collections.abc import Callable
import math

import didactic.api as dx
import torch
from torch import distributions as D

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.continuous._asymmetric_laplace import AsymmetricLaplace
from quivers.continuous._group_laplace import GroupLaplace
from quivers.continuous._truncated_normal import TruncatedNormal
from quivers.continuous.measure import Restrict
from quivers.continuous._zero_inflated_asymmetric_laplace import (
    ZeroInflatedAsymmetricLaplace,
)


def soft_threshold(value: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    r"""The proximal operator of :math:`\tau \lVert x \rVert_1`.

    .. math::

        \operatorname{prox}(v)_i = \operatorname{sign}(v_i)\max(\lvert v_i\rvert - \tau_i, 0).

    Parameters
    ----------
    value : torch.Tensor
        The point :math:`v`.
    threshold : torch.Tensor
        The nonnegative threshold :math:`\tau`, broadcast against ``value``.

    Returns
    -------
    torch.Tensor
        The thresholded point; entries with :math:`\lvert v_i\rvert \le \tau_i`
        are exactly zero.
    """
    return torch.sign(value) * torch.clamp(value.abs() - threshold, min=0.0)


def group_soft_threshold(
    value: torch.Tensor, threshold: torch.Tensor, dims: int = 1
) -> torch.Tensor:
    r"""The proximal operator of :math:`\tau \lVert x \rVert_2` on each group.

    A group is one entry of the leading axes, holding the trailing ``dims``
    axes:

    .. math::

        \operatorname{prox}(v)_g = v_g \max\Bigl(1 - \frac{\tau_g}{\lVert v_g \rVert_2}, 0\Bigr).

    Applied to the rows of a matrix it is the proximal operator of the mixed
    norm :math:`\tau \sum_g \lVert x_g \rVert_2 = \tau \lVert x \rVert_{2,1}`.

    Parameters
    ----------
    value : torch.Tensor
        The point, with at least ``dims`` axes.
    threshold : torch.Tensor
        The nonnegative threshold of each group, broadcast against the
        leading axes of ``value``.
    dims : int
        How many trailing axes form one group.

    Returns
    -------
    torch.Tensor
        The thresholded point; a group with :math:`\lVert v_g\rVert_2 \le \tau_g`
        is exactly zero.

    Raises
    ------
    ValueError
        If ``dims`` is not positive or exceeds the rank of ``value``.
    """
    if dims < 1 or dims > value.dim():
        raise ValueError(
            f"group_soft_threshold: a group of {dims} trailing axes needs a value "
            f"of at least that rank, got shape {tuple(value.shape)}"
        )
    axes = tuple(range(value.dim() - dims, value.dim()))
    norm = torch.linalg.vector_norm(value, dim=axes, keepdim=True)
    tau = torch.as_tensor(threshold, dtype=value.dtype, device=value.device)
    tau = tau.reshape(*tau.shape, *([1] * dims))
    scale = torch.clamp(
        1.0 - tau / torch.clamp(norm, min=torch.finfo(value.dtype).tiny), min=0.0
    )
    return value * scale


def project_interval(
    value: torch.Tensor,
    low: torch.Tensor | None,
    high: torch.Tensor | None,
) -> torch.Tensor:
    r"""The proximal operator of the indicator of :math:`[\ell, u]`: projection.

    Parameters
    ----------
    value : torch.Tensor
        The point.
    low : torch.Tensor or None
        The lower bounds, broadcast against ``value``; None for none.
    high : torch.Tensor or None
        The upper bounds; None for none.

    Returns
    -------
    torch.Tensor
        :math:`\min(\max(v, \ell), u)` entrywise.
    """
    result = value
    if low is not None:
        result = torch.maximum(result, torch.as_tensor(low).to(value))
    if high is not None:
        result = torch.minimum(result, torch.as_tensor(high).to(value))
    return result


class ProximalTerm(ValueModel):
    """One non-smooth term at fixed parameters.

    Parameters
    ----------
    operator : str
        The operator's name in diagnostics and refusals (``"l1"``,
        ``"group-l2"``, ``"interval"``, ``"nonnegative-l1"``).
    penalty : Callable[[torch.Tensor], torch.Tensor]
        :math:`g`: the term's non-smooth part at a point of its domain,
        summed to a scalar. Zero for a pure constraint inside it.
    proximal : Callable[[torch.Tensor, float], torch.Tensor]
        :math:`(v, t) \\mapsto \\operatorname{prox}_{t g}(v)`, whose result
        lies in the domain of :math:`g`.
    """

    operator: str
    penalty: Callable[[torch.Tensor], torch.Tensor] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    proximal: Callable[[torch.Tensor, float], torch.Tensor] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


type TermBuilder = Callable[[D.Distribution], ProximalTerm]
"""Builds the non-smooth part of a distribution's negative log density."""

type RoughReader = Callable[[D.Distribution], dict[str, torch.Tensor]]
"""Reads the parameters a distribution's non-smooth part is not smooth in."""


def _no_rough_parameters(distribution: D.Distribution) -> dict[str, torch.Tensor]:
    """No parameter: the non-smooth part is smooth in all of them.

    Parameters
    ----------
    distribution : torch.distributions.Distribution
        The distribution.

    Returns
    -------
    dict[str, torch.Tensor]
        Empty.
    """
    del distribution
    return {}


def _attributes(*names: str) -> RoughReader:
    """A reader of the named tensor attributes of a distribution.

    Parameters
    ----------
    *names : str
        The attributes.

    Returns
    -------
    RoughReader
        Reads each named attribute that holds a tensor.
    """

    def read(distribution: D.Distribution) -> dict[str, torch.Tensor]:
        found: dict[str, torch.Tensor] = {}
        for name in names:
            value = getattr(distribution, name, None)
            if isinstance(value, torch.Tensor):
                found[name] = value
        return found

    return read


class ProximalDeclaration(ValueModel):
    """A family's declaration that its density is not smooth in its value.

    Parameters
    ----------
    family : str
        The family's name, for messages.
    term : TermBuilder or None
        The split of its negative log density at a distribution's
        parameters, or None when the family declares no proximal operator.
    reason : str
        Why the density is not smooth, as a refusal states it.
    rough : RoughReader
        Reads the parameters the non-smooth part :math:`g` is not
        differentiable in, such as a Laplace location: a term may depend on
        other latents through its other parameters only, such as a Laplace
        scale.
    """

    family: str
    term: TermBuilder | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    reason: str = ""
    rough: RoughReader = dx.field(
        default=_no_rough_parameters, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


_DECLARATIONS: dict[type[D.Distribution], ProximalDeclaration] = {}


def declare_proximal(
    distribution: type[D.Distribution], declaration: ProximalDeclaration
) -> None:
    """Declare that a distribution class's density is non-smooth in its value.

    Parameters
    ----------
    distribution : type[torch.distributions.Distribution]
        The class; subclasses inherit the declaration unless they declare
        their own.
    declaration : ProximalDeclaration
        Its split, or its refusal.

    Raises
    ------
    ValueError
        If the class already has a declaration of its own.
    """
    if distribution in _DECLARATIONS:
        raise ValueError(
            f"{distribution.__name__} already declares its non-smooth term"
        )
    _DECLARATIONS[distribution] = declaration


def proximal_declaration(
    distribution: D.Distribution,
) -> tuple[ProximalDeclaration, D.Distribution] | None:
    """The declaration that applies to a distribution, if any.

    `torch.distributions.Independent` reinterprets batch axes as event
    axes without changing the density's pointwise form, so the declaration
    of its base applies, at the base distribution.

    Parameters
    ----------
    distribution : torch.distributions.Distribution
        The distribution at its parameters.

    Returns
    -------
    tuple[ProximalDeclaration, torch.distributions.Distribution] or None
        The declaration and the distribution it applies to, or None when
        the distribution is smooth in its value.
    """
    while isinstance(distribution, D.Independent):
        distribution = distribution.base_dist
    for cls in type(distribution).__mro__:
        declaration = _DECLARATIONS.get(cls)
        if declaration is not None:
            return declaration, distribution
    return None


def _laplace_term(distribution: D.Distribution) -> ProximalTerm:
    assert isinstance(distribution, D.Laplace)
    loc, scale = distribution.loc, distribution.scale
    return ProximalTerm(
        operator="l1",
        penalty=lambda x: ((x - loc).abs() / scale).sum(),
        proximal=lambda v, t: loc + soft_threshold(v - loc, t / scale),
    )


def _group_laplace_term(distribution: D.Distribution) -> ProximalTerm:
    assert isinstance(distribution, GroupLaplace)
    loc, scale = distribution.loc, distribution.scale
    return ProximalTerm(
        operator="group-l2",
        penalty=lambda x: (torch.linalg.vector_norm(x - loc, dim=-1) / scale).sum(),
        proximal=lambda v, t: loc + group_soft_threshold(v - loc, t / scale),
    )


def _uniform_term(distribution: D.Distribution) -> ProximalTerm:
    """The box of a uniform law, whose upper end it excludes.

    `torch.distributions.Uniform` has support :math:`[a, b)`, so the
    projection is onto :math:`[a, b^-]`, with :math:`b^-` the largest
    representable number below :math:`b`: the nearest point of the support
    to any point above it.

    Parameters
    ----------
    distribution : torch.distributions.Distribution
        A uniform law.

    Returns
    -------
    ProximalTerm
        The projection, with zero penalty.
    """
    assert isinstance(distribution, D.Uniform)
    low = distribution.low
    high = torch.nextafter(distribution.high, distribution.high.new_tensor(-math.inf))
    return ProximalTerm(
        operator="interval",
        penalty=lambda x: x.new_zeros(()),
        proximal=lambda v, t: project_interval(v, low, high),
    )


def _exponential_term(distribution: D.Distribution) -> ProximalTerm:
    assert isinstance(distribution, D.Exponential)
    rate = distribution.rate
    return ProximalTerm(
        operator="nonnegative-l1",
        penalty=lambda x: (rate * x).sum(),
        proximal=lambda v, t: torch.clamp(v - t * rate, min=0.0),
    )


def _half_line_term(distribution: D.Distribution) -> ProximalTerm:
    return ProximalTerm(
        operator="nonnegative",
        penalty=lambda x: x.new_zeros(()),
        proximal=lambda v, t: torch.clamp(v, min=0.0),
    )


def _restricted_base(distribution: D.Distribution) -> D.Distribution:
    """The base of a restriction, checked to be scalar.

    Parameters
    ----------
    distribution : torch.distributions.Distribution
        A `Restrict`.

    Returns
    -------
    torch.distributions.Distribution
        Its base.

    Raises
    ------
    ValueError
        If the base has event axes, so the restriction is not a box.
    """
    assert isinstance(distribution, Restrict)
    if distribution.base.event_shape:
        raise ValueError(
            "a restriction of a vector law is not a box, and declares no "
            "proximal operator"
        )
    return distribution.base


def _restrict_term(distribution: D.Distribution) -> ProximalTerm:
    assert isinstance(distribution, Restrict)
    base = _restricted_base(distribution)
    low, high = distribution.low, distribution.high
    for closed, bound in (
        (distribution.lower_closed, low),
        (distribution.upper_closed, high),
    ):
        if bound is not None and not bool(torch.as_tensor(closed).all()):
            raise ValueError(
                "an open end of a restriction is not closed, so the restriction "
                "has no projection"
            )
    inner = proximal_declaration(base)
    if inner is None:
        return ProximalTerm(
            operator="interval",
            penalty=lambda x: x.new_zeros(()),
            proximal=lambda v, t: project_interval(v, low, high),
        )
    declaration, at = inner
    if declaration.term is None:
        raise ValueError(
            f"the restricted {declaration.family} law is not smooth: "
            f"{declaration.reason}"
        )
    base_term = declaration.term(at)
    return ProximalTerm(
        operator=f"interval({base_term.operator})",
        penalty=base_term.penalty,
        proximal=lambda v, t: project_interval(base_term.proximal(v, t), low, high),
    )


def _restrict_rough(distribution: D.Distribution) -> dict[str, torch.Tensor]:
    assert isinstance(distribution, Restrict)
    found = _attributes("low", "high")(distribution)
    inner = proximal_declaration(_restricted_base(distribution))
    if inner is not None:
        for name, value in inner[0].rough(inner[1]).items():
            found[f"base.{name}"] = value
    return found


def _truncated_normal_term(distribution: D.Distribution) -> ProximalTerm:
    assert isinstance(distribution, TruncatedNormal)
    low, high = distribution.low, distribution.high
    return ProximalTerm(
        operator="interval",
        penalty=lambda x: x.new_zeros(()),
        proximal=lambda v, t: project_interval(v, low, high),
    )


declare_proximal(
    D.Laplace,
    ProximalDeclaration(
        family="Laplace",
        term=_laplace_term,
        reason="its density has a kink at its location",
        rough=_attributes("loc"),
    ),
)
declare_proximal(
    GroupLaplace,
    ProximalDeclaration(
        family="GroupLaplace",
        term=_group_laplace_term,
        reason="its density has a cone point at its location",
        rough=_attributes("loc"),
    ),
)
declare_proximal(
    D.Uniform,
    ProximalDeclaration(
        family="Uniform",
        term=_uniform_term,
        reason="its density jumps at the ends of its interval",
        rough=_attributes("low", "high"),
    ),
)
declare_proximal(
    D.Exponential,
    ProximalDeclaration(
        family="Exponential",
        term=_exponential_term,
        reason="its density jumps at zero",
    ),
)
for _half, _name in (
    (D.HalfNormal, "HalfNormal"),
    (D.HalfCauchy, "HalfCauchy"),
):
    declare_proximal(
        _half,
        ProximalDeclaration(
            family=_name, term=_half_line_term, reason="its density jumps at zero"
        ),
    )
declare_proximal(
    TruncatedNormal,
    ProximalDeclaration(
        family="TruncatedNormal",
        term=_truncated_normal_term,
        reason="its density jumps at the ends of its interval",
        rough=_attributes("low", "high"),
    ),
)
declare_proximal(
    Restrict,
    ProximalDeclaration(
        family="Restrict",
        term=_restrict_term,
        reason="its density jumps at the ends of its interval",
        rough=_restrict_rough,
    ),
)
declare_proximal(
    AsymmetricLaplace,
    ProximalDeclaration(
        family="AsymmetricLaplace",
        reason="its density has a kink at its location, and the family declares "
        "no proximal operator",
        rough=_attributes("loc"),
    ),
)
declare_proximal(
    ZeroInflatedAsymmetricLaplace,
    ProximalDeclaration(
        family="ZeroInflatedAsymmetricLaplace",
        reason="its density has a kink at its location and an atom at zero, and "
        "the family declares no proximal operator",
        rough=_attributes("loc"),
    ),
)


__all__ = [
    "ProximalDeclaration",
    "ProximalTerm",
    "RoughReader",
    "TermBuilder",
    "declare_proximal",
    "group_soft_threshold",
    "project_interval",
    "proximal_declaration",
    "soft_threshold",
]
