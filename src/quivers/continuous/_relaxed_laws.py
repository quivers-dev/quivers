"""Relaxed Bernoulli and categorical laws computed from exact log-odds.

`torch.distributions.RelaxedBernoulli`, `RelaxedOneHotCategorical` and
`ContinuousBernoulli` move a probability into ``[eps, 1 - eps]`` before
taking its logarithm. A probability below ``eps``, about ``1.2e-7`` in single
precision and ``2.2e-16`` in double, is then scored, and drawn from, as if it
were ``eps``. The classes here take the logarithm of the probability itself,
and draw from the logits without forming a rounded probability, so a law
written with ``probs`` is the law written with the corresponding ``logits``.

The probabilities are strictly between zero and one. At either end the
relaxed laws have no density on the interior of their support.

References
----------
Maddison, C. J., Mnih, A., and Teh, Y. W. (2017). The Concrete Distribution:
A Continuous Relaxation of Discrete Random Variables. *ICLR*.
https://doi.org/10.48550/arXiv.1611.00712

Loaiza-Ganem, G. and Cunningham, J. P. (2019). The continuous Bernoulli:
fixing a pervasive error in variational autoencoders. *NeurIPS*.
https://doi.org/10.48550/arXiv.1907.06845
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.distributions as D
import torch.nn.functional as F
from torch.distributions.relaxed_bernoulli import LogitRelaxedBernoulli
from torch.distributions.utils import clamp_probs


def _log_odds(
    probs: torch.Tensor | float | None, logits: torch.Tensor | float | None
) -> torch.Tensor:
    """The log-odds of the parameter given.

    Parameters
    ----------
    probs : torch.Tensor | float | None
        Probabilities strictly between zero and one.
    logits : torch.Tensor | float | None
        The log-odds; exactly one of the two is given.

    Returns
    -------
    torch.Tensor
        The log-odds, those of ``probs`` computed without moving it.

    Raises
    ------
    ValueError
        If both or neither are given.
    """
    if (probs is None) == (logits is None):
        raise ValueError("give exactly one of `probs` and `logits`")
    if probs is None:
        return torch.as_tensor(logits)
    given = torch.as_tensor(probs)
    return given.log() - torch.log1p(-given)


class _ExactLogitRelaxedBernoulli(LogitRelaxedBernoulli):
    """The logit of a relaxed Bernoulli value, drawn from the exact log-odds.

    Parameters
    ----------
    temperature : torch.Tensor
        The relaxation temperature.
    logits : torch.Tensor
        The log-odds.
    """

    def __init__(self, temperature: torch.Tensor, logits: torch.Tensor) -> None:
        super().__init__(temperature, logits=logits)

    def expand(
        self,
        batch_shape: torch.Size | Sequence[int],
        _instance: LogitRelaxedBernoulli | None = None,
    ) -> _ExactLogitRelaxedBernoulli:
        """The law broadcast to a larger batch shape.

        Parameters
        ----------
        batch_shape : torch.Size | Sequence[int]
            The batch shape.
        _instance : LogitRelaxedBernoulli | None
            Unused; `torch.distributions` passes it to a subclass that
            reuses its parent's method.

        Returns
        -------
        _ExactLogitRelaxedBernoulli
            The law with its log-odds broadcast.
        """
        shape = torch.Size(batch_shape)
        return _ExactLogitRelaxedBernoulli(self.temperature, self.logits.expand(shape))

    def rsample(
        self, sample_shape: torch.Size | Sequence[int] = torch.Size()
    ) -> torch.Tensor:
        """Draw reparameterized values: logistic noise about the log-odds.

        Parameters
        ----------
        sample_shape : torch.Size | Sequence[int]
            Leading sample dimensions.

        Returns
        -------
        torch.Tensor
            The draws, on the logit scale.
        """
        shape = self._extended_shape(torch.Size(sample_shape))
        uniform = clamp_probs(
            torch.rand(shape, dtype=self.logits.dtype, device=self.logits.device)
        )
        noise = uniform.log() - torch.log1p(-uniform)
        return (noise + self.logits) / self.temperature


class RelaxedBernoulli(D.RelaxedBernoulli):
    """A relaxed Bernoulli law scored and drawn from its exact log-odds.

    Parameters
    ----------
    temperature : torch.Tensor
        The relaxation temperature.
    probs : torch.Tensor | float | None
        The success probability, strictly between zero and one.
    logits : torch.Tensor | float | None
        The log-odds; exactly one of `probs` and `logits` is given.
    validate_args : bool | None
        Whether to validate the parameters and the scored values.

    Raises
    ------
    ValueError
        If both or neither of `probs` and `logits` are given.
    """

    def __init__(
        self,
        temperature: torch.Tensor,
        probs: torch.Tensor | float | None = None,
        logits: torch.Tensor | float | None = None,
        validate_args: bool | None = None,
    ) -> None:
        D.TransformedDistribution.__init__(
            self,
            _ExactLogitRelaxedBernoulli(temperature, _log_odds(probs, logits)),
            D.SigmoidTransform(),
            validate_args=validate_args,
        )

    def expand(
        self,
        batch_shape: torch.Size | Sequence[int],
        _instance: D.RelaxedBernoulli | None = None,
    ) -> RelaxedBernoulli:
        """The law broadcast to a larger batch shape.

        Parameters
        ----------
        batch_shape : torch.Size | Sequence[int]
            The batch shape.
        _instance : D.RelaxedBernoulli | None
            Unused, as in the base law.

        Returns
        -------
        RelaxedBernoulli
            The law with its log-odds broadcast.
        """
        shape = torch.Size(batch_shape)
        expanded = RelaxedBernoulli(
            self.temperature, logits=self.logits.expand(shape), validate_args=False
        )
        expanded._validate_args = self._validate_args
        return expanded


class RelaxedOneHotCategorical(D.RelaxedOneHotCategorical):
    """A relaxed categorical law scored and drawn from its exact log weights.

    Parameters
    ----------
    temperature : torch.Tensor
        The relaxation temperature.
    probs : torch.Tensor | None
        Category probabilities, every one positive.
    logits : torch.Tensor | None
        Unnormalized log weights; exactly one of `probs` and `logits` is
        given.
    validate_args : bool | None
        Whether to validate the parameters and the scored values.

    Raises
    ------
    ValueError
        If both or neither of `probs` and `logits` are given.
    """

    def __init__(
        self,
        temperature: torch.Tensor,
        probs: torch.Tensor | None = None,
        logits: torch.Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        if (probs is None) == (logits is None):
            raise ValueError("give exactly one of `probs` and `logits`")
        super().__init__(
            temperature,
            logits=logits if probs is None else torch.as_tensor(probs).log(),
            validate_args=validate_args,
        )

    def expand(
        self,
        batch_shape: torch.Size | Sequence[int],
        _instance: D.RelaxedOneHotCategorical | None = None,
    ) -> RelaxedOneHotCategorical:
        """The law broadcast to a larger batch shape.

        Parameters
        ----------
        batch_shape : torch.Size | Sequence[int]
            The batch shape.
        _instance : D.RelaxedOneHotCategorical | None
            Unused; the weights are broadcast directly.

        Returns
        -------
        RelaxedOneHotCategorical
            The law with its log weights broadcast.
        """
        shape = torch.Size(batch_shape)
        expanded = RelaxedOneHotCategorical(
            self.temperature,
            logits=self.logits.expand(shape + self.event_shape),
            validate_args=False,
        )
        expanded._validate_args = self._validate_args
        return expanded

    def rsample(
        self, sample_shape: torch.Size | Sequence[int] = torch.Size()
    ) -> torch.Tensor:
        """Draw reparameterized points of the simplex's interior.

        Parameters
        ----------
        sample_shape : torch.Size | Sequence[int]
            Leading sample dimensions.

        Returns
        -------
        torch.Tensor
            The draws. An entry too small for the dtype is its smallest normal
            number, since the law has no density at zero.
        """
        drawn = super().rsample(torch.Size(sample_shape))
        return drawn.clamp_min(torch.finfo(drawn.dtype).tiny)

    def sample(
        self, sample_shape: torch.Size | Sequence[int] = torch.Size()
    ) -> torch.Tensor:
        """Draw points of the simplex's interior without gradients.

        Parameters
        ----------
        sample_shape : torch.Size | Sequence[int]
            Leading sample dimensions.

        Returns
        -------
        torch.Tensor
            The draws.
        """
        with torch.no_grad():
            return self.rsample(sample_shape)


class ContinuousBernoulli(D.ContinuousBernoulli):
    """A continuous Bernoulli law computed from its exact log-odds.

    `torch.distributions.ContinuousBernoulli` computes its normalizer from a
    probability, which rounds to one once the logit passes about 17 in single
    precision. In the logit ``l`` the normalizer is ``C(l) = l / tanh(l / 2)``,
    and the log density at ``x`` is

        x log sigmoid(l) + (1 - x) log sigmoid(-l) + log C(l).

    The distribution function, its inverse and the first two moments are
    computed from ``l`` too. Near zero, where each quotient cancels, its
    Taylor series replaces it.

    Parameters
    ----------
    probs : torch.Tensor | float | None
        The parameter on the probability scale, strictly between zero and one.
    logits : torch.Tensor | float | None
        The log-odds; exactly one of `probs` and `logits` is given.
    validate_args : bool | None
        Whether to validate the parameters and the scored values.

    Raises
    ------
    ValueError
        If both or neither of `probs` and `logits` are given.
    """

    _SERIES_BOUND = 0.1

    def __init__(
        self,
        probs: torch.Tensor | float | None = None,
        logits: torch.Tensor | float | None = None,
        validate_args: bool | None = None,
    ) -> None:
        super().__init__(logits=_log_odds(probs, logits), validate_args=validate_args)

    def expand(
        self,
        batch_shape: torch.Size | Sequence[int],
        _instance: D.ContinuousBernoulli | None = None,
    ) -> ContinuousBernoulli:
        """The law broadcast to a larger batch shape.

        Parameters
        ----------
        batch_shape : torch.Size | Sequence[int]
            The batch shape.
        _instance : D.ContinuousBernoulli | None
            Unused; the log-odds are broadcast directly.

        Returns
        -------
        ContinuousBernoulli
            The law with its log-odds broadcast.
        """
        shape = torch.Size(batch_shape)
        expanded = ContinuousBernoulli(
            logits=self.logits.expand(shape), validate_args=False
        )
        expanded._validate_args = self._validate_args
        return expanded

    def _branches(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The log-odds split between the series and the closed forms.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Which log-odds take the series; those log-odds, zero elsewhere;
            and the others, one where the series applies. Each branch is
            evaluated inside its own range, so neither forms a non-finite
            value or gradient that the other's mask would have to hide.
        """
        logits = self.logits
        near = logits.abs() < self._SERIES_BOUND
        return (
            near,
            torch.where(near, logits, torch.zeros_like(logits)),
            torch.where(near, torch.ones_like(logits), logits),
        )

    def _log_normalizer_at_logits(self) -> torch.Tensor:
        """The log normalizer ``log C(l)``.

        Returns
        -------
        torch.Tensor
            The log normalizer at each logit.
        """
        near, small, large = self._branches()
        magnitude = large.abs()
        closed = torch.log(magnitude) - torch.log(torch.tanh(magnitude / 2.0))
        square = small.square()
        series = math.log(2.0) + torch.log1p(
            square
            * (
                1.0 / 12.0
                - square * (1.0 / 720.0 - square * (1.0 / 30240.0 - square / 1209600.0))
            )
        )
        return torch.where(near, series, closed)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """The log density at a point of the unit interval.

        Parameters
        ----------
        value : torch.Tensor
            The points.

        Returns
        -------
        torch.Tensor
            The log densities.

        Raises
        ------
        ValueError
            If the law validates and a point lies outside the interval.
        """
        if self._validate_args:
            self._validate_sample(value)
        value, logits = torch.broadcast_tensors(value, self.logits)
        return (
            value * F.logsigmoid(logits)
            + (1.0 - value) * F.logsigmoid(-logits)
            + self._log_normalizer_at_logits()
        )

    def cdf(self, value: torch.Tensor) -> torch.Tensor:
        """The probability of a value at or below a point.

        Parameters
        ----------
        value : torch.Tensor
            The points.

        Returns
        -------
        torch.Tensor
            ``expm1(l x) / expm1(l)``, the point itself at ``l = 0``.

        Raises
        ------
        ValueError
            If the law validates and a point lies outside the interval.
        """
        if self._validate_args:
            self._validate_sample(value)
        point, logits = torch.broadcast_tensors(value.clamp(0.0, 1.0), self.logits)
        flat = logits == 0.0
        slope = -torch.where(flat, torch.ones_like(logits), logits).abs()
        # The law at ``-l`` is the reflection of the law at ``l``.
        side = torch.where(logits > 0.0, 1.0 - point, point)
        lower = torch.expm1(slope * side) / torch.expm1(slope)
        return torch.where(flat, point, torch.where(logits > 0.0, 1.0 - lower, lower))

    def icdf(self, value: torch.Tensor) -> torch.Tensor:
        """The point below which a given probability lies.

        Parameters
        ----------
        value : torch.Tensor
            Probabilities.

        Returns
        -------
        torch.Tensor
            ``log1p(u expm1(l)) / l``, the probability itself at ``l = 0``.
        """
        level, logits = torch.broadcast_tensors(value, self.logits)
        flat = logits == 0.0
        slope = -torch.where(flat, torch.ones_like(logits), logits).abs()
        side = torch.where(logits > 0.0, 1.0 - level, level)
        lower = torch.log1p(side * torch.expm1(slope)) / slope
        return torch.where(flat, level, torch.where(logits > 0.0, 1.0 - lower, lower))

    def rsample(
        self, sample_shape: torch.Size | Sequence[int] = torch.Size()
    ) -> torch.Tensor:
        """Draw reparameterized values by inverting the distribution function.

        Parameters
        ----------
        sample_shape : torch.Size | Sequence[int]
            Leading sample dimensions.

        Returns
        -------
        torch.Tensor
            The draws.
        """
        shape = self._extended_shape(torch.Size(sample_shape))
        return self.icdf(
            torch.rand(shape, dtype=self.logits.dtype, device=self.logits.device)
        )

    def sample(
        self, sample_shape: torch.Size | Sequence[int] = torch.Size()
    ) -> torch.Tensor:
        """Draw values without gradients.

        Parameters
        ----------
        sample_shape : torch.Size | Sequence[int]
            Leading sample dimensions.

        Returns
        -------
        torch.Tensor
            The draws.
        """
        with torch.no_grad():
            return self.rsample(sample_shape)

    @property
    def mean(self) -> torch.Tensor:
        """The mean, ``1 / (1 - exp(-l)) - 1 / l``.

        Returns
        -------
        torch.Tensor
            The mean at each logit.
        """
        near, small, large = self._branches()
        closed = -1.0 / torch.expm1(-large) - 1.0 / large
        square = small.square()
        series = 0.5 + small * (
            1.0 / 12.0
            - square * (1.0 / 720.0 - square * (1.0 / 30240.0 - square / 1209600.0))
        )
        return torch.where(near, series, closed)

    @property
    def variance(self) -> torch.Tensor:
        """The variance, ``1 / l^2 - 1 / (4 sinh(l / 2)^2)``.

        Returns
        -------
        torch.Tensor
            The variance at each logit.
        """
        near, small, large = self._branches()
        magnitude = large.abs()
        decay = torch.exp(-magnitude)
        closed = magnitude.pow(-2) - decay / torch.expm1(-magnitude).square()
        square = small.square()
        series = 1.0 / 12.0 - square * (
            1.0 / 240.0 - square * (1.0 / 6048.0 - square / 172800.0)
        )
        return torch.where(near, series, closed)

    def entropy(self) -> torch.Tensor:
        """The differential entropy.

        Returns
        -------
        torch.Tensor
            Minus the mean log density at each logit.
        """
        mean = self.mean
        return -(
            mean * F.logsigmoid(self.logits)
            + (1.0 - mean) * F.logsigmoid(-self.logits)
            + self._log_normalizer_at_logits()
        )
