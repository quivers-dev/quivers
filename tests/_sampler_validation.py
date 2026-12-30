"""Checks of a sampler against a posterior whose marginals are known exactly.

`exact_start_statistics` starts independent replicates at exact posterior
draws and moves each by a few transitions of a fixed kernel. A kernel that
leaves the posterior invariant keeps every replicate exactly
posterior-distributed, however slowly it mixes, so the final values are
independent posterior draws and a distribution-free bound applies.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from scipy.stats import beta

from quivers.continuous.programs import MonadicProgram
from quivers.inference.mcmc import MCMC, NUTSKernel
from quivers.inference.mcmc.kernel import KernelState


def independent_dirichlets(
    rows: int, priors: Mapping[str, tuple[float, float]], observed: tuple[str, ...]
) -> str:
    """Write a program of independent two-category probability vectors.

    Parameters
    ----------
    rows : int
        Number of observed rows.
    priors : Mapping[str, tuple[float, float]]
        Each Dirichlet site's concentration, by site name.
    observed : tuple[str, ...]
        The sites whose categorical draws are observed; the draws of site
        ``p`` are the data ``y_p``.

    Returns
    -------
    str
        The source, whose posterior is a Beta distribution for the first
        coordinate of every site, independently.
    """
    draws = "\n".join(
        f"    let {name} <- sample Dirichlet(concentration={list(alpha)})"
        for name, alpha in priors.items()
    )
    observations = "\n".join(
        f"    observe y_{name} : Row <- Categorical(probs={name})" for name in observed
    )
    first = next(iter(priors))
    return (
        f"object Row : FinSet {rows}\nobject Value : Real 1\n\n"
        f"program independent : Row -> Value\n{draws}\n{observations}\n"
        f"    return {first}\n\nexport independent\n"
    )


def dkw_radius(draws: int, false_alarm: float) -> float:
    """The Dvoretzky-Kiefer-Wolfowitz radius with Massart's constant.

    Parameters
    ----------
    draws : int
        Number of independent draws.
    false_alarm : float
        The probability allowed to the event.

    Returns
    -------
    float
        ``r`` such that the empirical distribution function of ``draws``
        independent draws leaves the ``r``-band about the true one with
        probability at most ``false_alarm``, at every sample size.
    """
    return math.sqrt(math.log(2.0 / false_alarm) / (2.0 * draws))


def uniform_distance(values: torch.Tensor) -> float:
    """The Kolmogorov distance of a sample from the uniform distribution.

    Parameters
    ----------
    values : torch.Tensor
        The sample, shape ``(N,)``.

    Returns
    -------
    float
        ``sup_u |F_N(u) - u|``.
    """
    ordered = values.double().sort().values
    count = ordered.numel()
    ranks = torch.arange(1, count + 1, dtype=torch.float64)
    above = (ranks / count - ordered).max()
    below = (ordered - (ranks - 1) / count).max()
    return float(torch.maximum(above, below))


def exact_start_statistics(
    model: MonadicProgram,
    data: Mapping[str, torch.Tensor],
    marginals: Mapping[str, tuple[float, float]],
    kernels: list[NUTSKernel],
    *,
    replicates: int,
    transitions: int,
    seed: int,
) -> dict[str, float]:
    """Move exact posterior draws and measure their distance from the posterior.

    Parameters
    ----------
    model : MonadicProgram
        The program, whose posterior is a product over its sites.
    data : Mapping[str, torch.Tensor]
        Its observations.
    marginals : Mapping[str, tuple[float, float]]
        The exact Beta parameters of each two-category site's first
        coordinate.
    kernels : list[NUTSKernel]
        Kernels whose adaptation is over; each moves ``replicates`` draws.
    replicates : int
        Independent starting draws per kernel.
    transitions : int
        Transitions each draw is moved by.
    seed : int
        The seed of the starting draws and of the transitions.

    Returns
    -------
    dict[str, float]
        For each site, the Kolmogorov distance between the final values'
        exact distribution function transforms and the uniform
        distribution, over ``len(kernels) * replicates`` draws.
    """
    setup = MCMC(kernels[0], num_warmup=0, num_samples=1, num_chains=1)._setup(
        model, torch.zeros(1, 1), dict(data), "exact_start_statistics", seed
    )
    registry, potential = setup.registry, setup.potential
    generator = torch.Generator().manual_seed(seed)
    transformed: dict[str, list[float]] = {name: [] for name in marginals}
    for kernel in kernels:
        kernel._set_generator(generator)
        for _ in range(replicates):
            uniforms = torch.rand(len(marginals), generator=generator).double()
            start = {
                name: torch.tensor(
                    [value := float(beta.ppf(float(u), *parameters)), 1.0 - value],
                    dtype=torch.float64,
                )
                for u, (name, parameters) in zip(
                    uniforms, marginals.items(), strict=True
                )
            }
            coordinates, _ = registry.to_unconstrained(start)
            position = registry.flatten_unconstrained(coordinates).float()
            state = KernelState(position=position)
            for _ in range(transitions):
                state = kernel.step(state, potential)
            final, _ = registry.to_constrained(
                registry.unflatten_unconstrained(state.position.double())
            )
            for name, parameters in marginals.items():
                transformed[name].append(
                    float(beta.cdf(float(final[name][0]), *parameters))
                )
    return {
        name: uniform_distance(torch.tensor(values, dtype=torch.float64))
        for name, values in transformed.items()
    }
