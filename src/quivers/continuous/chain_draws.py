"""Draws of a marginalized chain's states by forward filtering, backward sampling.

A marginalized chain sums its states out of the joint, so a run that is
given no value for one of its observed sequences draws that sequence from
the chain's law given the responses that are bound. The states are drawn
first, jointly, from their posterior given those responses, by forward
filtering and backward sampling (FFBS): the forward pass of the chain's
message algebra keeps each position's filtered message, and the backward
pass draws the last state from its filtered law and each earlier state
from its filtered law conditioned on the state drawn after it. The
response is then drawn at each position from its family given the drawn
states.

For finite messages the backward step draws ``z_t`` with probability
proportional to ``alpha_t(i) * pair_{t+1}(i, z_{t+1})``, where ``alpha_t``
is the filtered law and ``pair_{t+1}`` holds the transition weight and the
bound responses' weights of the following position. For Gaussian messages
it draws ``s_t ~ N(m_t + J (s_{t+1} - m_{t+1}^-), P_t - J P_{t+1}^- J^T)``
with ``J = P_t F_{t+1}^T (P_{t+1}^-)^+``, the conditional law of the
filtered state given the next one [@carter1994gibbs; @fruhwirth1994data].
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch.distributions import constraints

from quivers._positions import map_position_values, reject_unless
from quivers.continuous.morphisms import AnySpace, ContinuousMorphism


class ChainLawRefused(ValueError):
    """A marginalized chain's response has no law the runtime computes.

    Parameters
    ----------
    code : str
        A stable code, ``scan:marginal:<reason>:<cell>``.
    message : str
        What was asked of the chain and why it is refused.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class GaussianSequence(ContinuousMorphism):
    """The site of a sequence a chain with Gaussian messages observes.

    The chain's score holds the sequence's density and its response law
    draws it, so the site declares only what every Gaussian response is:
    real valued. Its width is the observation's, read when the chain runs.

    Parameters
    ----------
    cell : str
        The chain's cell, for diagnostics.
    response : str
        The observed name.
    space : AnySpace
        The chain's state space, the space the observation reads.
    """

    def __init__(self, cell: str, response: str, space: AnySpace) -> None:
        super().__init__(space, space)
        self.cell = cell
        self.response = response

    @property
    def support(self) -> constraints.Constraint:
        """Every real value.

        Returns
        -------
        constraints.Constraint
            ``constraints.real``.
        """
        return constraints.real

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Score nothing: the chain's score holds the density.

        Parameters
        ----------
        x : torch.Tensor
            The step's input.
        y : torch.Tensor
            The sequence.

        Returns
        -------
        torch.Tensor
            Zero.
        """
        del x
        return torch.zeros((), dtype=y.dtype, device=y.device)

    def rsample(
        self, x: torch.Tensor, sample_shape: torch.Size = torch.Size()
    ) -> torch.Tensor:
        """Refuse a draw without the chain: the positions share its states.

        Parameters
        ----------
        x : torch.Tensor
            The step's input.
        sample_shape : torch.Size
            Leading sampling dimensions.

        Returns
        -------
        torch.Tensor
            Never returns.

        Raises
        ------
        ChainLawRefused
            ``scan:marginal:draw:<cell>``.
        """
        del x, sample_shape
        raise ChainLawRefused(
            f"scan:marginal:draw:{self.cell}",
            f"{self.response!r} is drawn with the states of the chain over "
            f"{self.cell!r}, through its response law, and has no draw alone",
        )


def psd_root(covariance: torch.Tensor) -> torch.Tensor:
    """A square root of a symmetric positive semidefinite matrix.

    The root is ``V diag(sqrt(w)) V^T`` from the eigendecomposition
    ``V diag(w) V^T`` of the symmetric part, with eigenvalues that rounding
    made negative read as zero, so a singular covariance (an exact
    observation, a deterministic transition) has a root.

    Parameters
    ----------
    covariance : torch.Tensor
        ``(n, n)``.

    Returns
    -------
    torch.Tensor
        ``L`` with ``L L^T`` equal to the covariance up to rounding.
    """
    symmetric = 0.5 * (covariance + covariance.transpose(-1, -2))
    values, vectors = torch.linalg.eigh(symmetric)
    return vectors * values.clamp_min(0.0).sqrt().unsqueeze(-2)


def gaussian_draw(mean: torch.Tensor, covariance: torch.Tensor) -> torch.Tensor:
    """One draw of ``N(mean, covariance)`` with a semidefinite covariance.

    Parameters
    ----------
    mean : torch.Tensor
        ``(n,)``.
    covariance : torch.Tensor
        ``(n, n)``, symmetric positive semidefinite.

    Returns
    -------
    torch.Tensor
        ``(n,)``.
    """
    noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device)
    return mean + psd_root(covariance) @ noise


def gaussian_path(
    filtered: Sequence[tuple[torch.Tensor, torch.Tensor]],
    predicted: Sequence[tuple[torch.Tensor, torch.Tensor]],
    transitions: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    """Draw the states of a Gaussian chain given its filtered messages.

    Parameters
    ----------
    filtered : Sequence[tuple[torch.Tensor, torch.Tensor]]
        The filtered mean and covariance after each visited position, in
        the order the filter visits them.
    predicted : Sequence[tuple[torch.Tensor, torch.Tensor]]
        The predicted mean and covariance at each visited position.
    transitions : Sequence[torch.Tensor]
        The transition matrix ``F`` into each visited position.

    Returns
    -------
    list[torch.Tensor]
        One state per visited position, in visiting order.
    """
    count = len(filtered)
    states: list[torch.Tensor] = [torch.empty(0)] * count
    mean, covariance = filtered[-1]
    states[-1] = gaussian_draw(mean, covariance)
    for index in range(count - 2, -1, -1):
        mean, covariance = filtered[index]
        ahead_mean, ahead_covariance = predicted[index + 1]
        smoother = (
            covariance
            @ transitions[index + 1].transpose(-1, -2)
            @ torch.linalg.pinv(ahead_covariance, hermitian=True)
        )
        conditional_mean = mean + smoother @ (states[index + 1] - ahead_mean)
        conditional_covariance = (
            covariance - smoother @ ahead_covariance @ smoother.transpose(-1, -2)
        )
        states[index] = gaussian_draw(conditional_mean, conditional_covariance)
    return states


def categorical_draw(logits: torch.Tensor) -> torch.Tensor:
    """One draw of a categorical law from unnormalized log weights.

    The draw is the index of the largest of the log weights perturbed by
    independent standard Gumbel noise, which is distributed as the
    categorical law, and reads no tensor data into Python, so it runs under
    a mapped transform.

    Parameters
    ----------
    logits : torch.Tensor
        ``(K,)``.

    Returns
    -------
    torch.Tensor
        The drawn index, a zero-dimensional integer tensor.
    """
    uniform = torch.rand(logits.shape, dtype=logits.dtype, device=logits.device)
    tiny = torch.finfo(logits.dtype).tiny
    gumbel = -torch.log(-torch.log(uniform.clamp_min(tiny)))
    return torch.argmax(logits + gumbel, dim=-1)


def _finite_evidence(
    log_filter: torch.Tensor,
    positions: tuple[torch.Tensor, ...],
    log_link: Callable[[tuple[torch.Tensor, ...]], torch.Tensor],
) -> torch.Tensor:
    """Sum a finite chain's log evidence in visit order.

    Adjacent factors compose by summing out their shared state. Groups of
    small state spaces compose these factors in a tree. For wider state
    spaces the normalized forward update avoids the extra state axis of
    the product. Factor evaluation is mapped in bounded groups in both
    cases. An enclosing mapped likelihood retains one verdict per run.

    Parameters
    ----------
    log_filter : torch.Tensor
        The normalized log weights of the initial states.
    positions : tuple[torch.Tensor, ...]
        One leading sequence axis in visit order on each input to a link.
    log_link : Callable
        The log weights from every previous state to every next state at
        one position, including the observation weights.

    Returns
    -------
    torch.Tensor
        The scalar log marginal probability of the observations.

    Raises
    ------
    ValueError
        If the link's domain checks refuse an input in a single chain.
    """
    states = log_filter.numel()
    length = len(positions[0])
    matrix_bytes = log_filter.element_size() * states**2
    workspace = 8 * 1024**2
    matrices = max(1, workspace // matrix_bytes)
    products = matrices // states
    # Short chains do not need cubic products of transition matrices to
    # replace quadratic updates of one state vector.
    use_tree = (
        length > states
        and products >= states
        and (not torch.is_grad_enabled() or length <= products * 8)
    )
    block = products if use_tree else matrices
    total = log_filter.new_zeros(())
    for start in range(0, length, block):
        data = tuple(values[start : start + block] for values in positions)
        links, valid = map_position_values(log_link, data)

        def refused_position() -> Exception:
            """Locate the first refusal and read its original diagnostic.

            Returns
            -------
            Exception
                A domain error if the link returned without its diagnostic.
            """
            first = int(torch.nonzero(~valid)[0, 0])
            log_link(tuple(values[first] for values in data))
            return ValueError(f"invalid chain weights at position {start + first}")

        reject_unless(valid, refused_position)
        if use_tree:
            while len(links) > 1:
                paired = len(links) // 2 * 2
                left = links[:paired:2].unsqueeze(-1)
                right = links[1:paired:2].unsqueeze(-3)
                weights = torch.logsumexp(left + right, dim=-2)
                links = torch.cat((weights, links[paired:]), dim=0)
        for link in links.unbind(0):
            table = torch.logsumexp(log_filter.unsqueeze(-1) + link, dim=0)
            evidence = torch.logsumexp(table, dim=0)
            total = total + evidence
            normalizer = evidence
            if not use_tree:
                # An impossible chain keeps its log weights at negative infinity.
                normalizer = evidence.clamp_min(torch.finfo(evidence.dtype).min)
            log_filter = table - normalizer
    return total


def finite_path(
    log_filters: Sequence[torch.Tensor], pairs: Sequence[torch.Tensor]
) -> list[torch.Tensor]:
    """Draw the states of a finite chain given its filtered messages.

    Parameters
    ----------
    log_filters : Sequence[torch.Tensor]
        The normalized log filtered law ``(K,)`` of the state before the
        first visited position, then after each visited position.
    pairs : Sequence[torch.Tensor]
        For each visited position, the log weight ``(K, K)`` of each
        previous state and next state: the transition's log probability
        and the log likelihood of the position's bound responses.

    Returns
    -------
    list[torch.Tensor]
        The state before the first visited position, then one state per
        visited position, in visiting order, each a zero-dimensional
        integer tensor.
    """
    count = len(log_filters)
    drawn: list[torch.Tensor] = [torch.empty(0)] * count
    drawn[-1] = categorical_draw(log_filters[-1])
    for index in range(count - 2, -1, -1):
        column = torch.index_select(pairs[index], -1, drawn[index + 1].reshape(1))
        drawn[index] = categorical_draw(log_filters[index] + column.squeeze(-1))
    return drawn


__all__ = [
    "ChainLawRefused",
    "GaussianSequence",
    "categorical_draw",
    "finite_path",
    "gaussian_draw",
    "gaussian_path",
    "psd_root",
]
