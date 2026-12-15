"""The message algebras a distribution family declares for marginalized chains.

A marginalized chain ``scan(cell, init=...)`` sums out a latent state that
its cell draws from a transition family and returns. Summing the states of
the whole chain out position by position needs a family of *messages*, the
filtering distributions ``p(z_t | o_1, ..., o_t)``, that is closed under the
two operations of one position:

* *prediction*, pushing the message through the transition law; and
* *update*, conditioning it on the position's observations, which also
  yields the position's evidence ``p(o_t | o_1, ..., o_{t-1})``.

The sum of the log evidences is the chain's log marginal likelihood. A
family declares which algebra its draws admit, and the chain machinery
reads that declaration and never a family's name:

* :class:`FiniteMessages`: a state over a finite set, messages are log
  weight vectors, and prediction and update are the
  `forward algorithm <https://en.wikipedia.org/wiki/Forward_algorithm>`_;
* :class:`GaussianMessages`: a state in a real vector space, messages are
  mean and covariance pairs, the transition's location is affine in the
  previous state and each observation's location is affine in the state,
  and prediction and update are the
  `Kalman filter <https://doi.org/10.1115/1.3662552>`_.
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx

type SpreadForm = Literal["covariance", "precision", "scale_tril", "scale"]
"""How a Gaussian family's spread parameter determines its covariance:
the covariance matrix itself, its inverse, its lower Cholesky factor, or a
standard deviation per coordinate (a diagonal covariance of its squares)."""


class GaussianSpread(dx.Model):
    """One parameter that fixes a Gaussian family's covariance.

    Parameters
    ----------
    parameter : str
        The family parameter's name, such as ``"covariance_matrix"``.
    form : SpreadForm
        How the parameter's value determines the covariance.
    """

    parameter: str
    form: Literal["covariance", "precision", "scale_tril", "scale"]


class ChainMessages(dx.TaggedUnion, discriminator="kind"):
    """The message algebra a transition family declares for marginalized chains."""


class FiniteMessages(ChainMessages):
    """Log weight vectors over a finite state: the forward algorithm.

    Parameters
    ----------
    probabilities : str
        The parameter giving the next state's probabilities.
    logits : str
        The parameter giving the next state's unnormalized log
        probabilities.
    """

    kind: Literal["finite"] = "finite"
    probabilities: str
    logits: str

    def parameters(self) -> tuple[str, ...]:
        """The parameters a transition may give, in declaration order.

        Returns
        -------
        tuple[str, ...]
            The probabilities and the logits parameters.
        """
        return (self.probabilities, self.logits)


class GaussianMessages(ChainMessages):
    """Mean and covariance pairs over a real state: the Kalman filter.

    Parameters
    ----------
    location : str
        The parameter giving the mean.
    spreads : tuple[GaussianSpread, ...]
        The alternative parameters that give the covariance; an
        application supplies exactly one.
    """

    kind: Literal["gaussian"] = "gaussian"
    location: str
    spreads: tuple[GaussianSpread, ...]

    def spread(self, parameter: str) -> GaussianSpread | None:
        """The spread a parameter name gives, if it is one.

        Parameters
        ----------
        parameter : str
            A family parameter's name.

        Returns
        -------
        GaussianSpread | None
            The declared spread, or ``None`` when the parameter is not one.
        """
        return next(
            (spread for spread in self.spreads if spread.parameter == parameter), None
        )


__all__ = [
    "ChainMessages",
    "FiniteMessages",
    "GaussianMessages",
    "GaussianSpread",
    "SpreadForm",
]
