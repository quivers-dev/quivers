"""A draw whose number of entries only the input data give."""

from __future__ import annotations

import pytest
import torch
import torch.distributions as td

from quivers.dsl import loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.inference.trace import trace
from quivers.inference import MCMC, NUTSKernel
from quivers.inference.registry import LatentRegistry


def _source(codomain: str, returned: str) -> str:
    """A Dirichlet of the data's length, read as class probabilities."""
    return (
        f"object T : FinSet 4\nprogram p : T -> {codomain}\n"
        "    let probs <- sample Dirichlet(concentration=alpha)\n"
        "    observe z : T <- Categorical(probs=probs)\n"
        f"    return {returned}\nexport p\n"
    )


_X = torch.zeros(1, 4, dtype=torch.float64)
_CASES = [
    ((1.0, 2.0), (0.4, 0.6), (0, 1, 1, 0)),
    ((1.0, 2.0, 3.0), (0.2, 0.3, 0.5), (0, 2, 2, 1)),
    ((2.0, 1.0, 1.5, 0.5, 1.0), (0.1, 0.2, 0.3, 0.15, 0.25), (4, 0, 3, 3)),
]


@pytest.mark.parametrize(
    ("codomain", "returned"), [("Real 1", "probs"), ("Real 1", "sum(probs)")]
)
@pytest.mark.parametrize(("alpha", "probs", "z"), _CASES)
def test_both_runtimes_score_it_at_the_length_of_the_data(
    codomain: str,
    returned: str,
    alpha: tuple[float, ...],
    probs: tuple[float, ...],
    z: tuple[int, ...],
) -> None:
    concentration = torch.tensor(alpha, dtype=torch.float64)
    value = torch.tensor(probs, dtype=torch.float64)
    classes = torch.tensor(z)
    expected = float(
        td.Dirichlet(concentration).log_prob(value) + value[classes].log().sum()
    )
    program = loads(_source(codomain, returned))
    run = program.run(
        "p", data={"alpha": concentration, "z": classes}, sites={"probs": value}, seed=0
    )
    assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)
    compiled = program.morphism.log_joint(
        _X, {"alpha": concentration, "probs": value[None], "z": classes}
    )
    assert compiled.tolist() == pytest.approx([expected], rel=1e-12)


def test_a_law_with_an_open_matrix_is_refused_until_its_inputs_are_sized() -> None:
    """The compiled runtime builds a matrix parameter at a fixed shape."""
    source = (
        "object T : FinSet 4\nprogram p : T -> Real 1\n"
        "    let x <- sample MultivariateNormal(loc=mu, scale_tril=L)\n"
        "    return x\nexport p\n"
    )
    with pytest.raises(CompileError, match="'x' fixes no event size") as refusal:
        loads(source)
    assert "declare its type" in str(refusal.value)
    assert "`mu : Real[Fin 3]`" in str(refusal.value)
    assert "over=" not in str(refusal.value)
    program = loads(source.replace("p :", "p(mu : Real[Fin 2]) :", 1))
    mu = torch.tensor([0.5, -1.0], dtype=torch.float64)
    factor = torch.tensor([[2.0, 0.0], [0.5, 1.5]], dtype=torch.float64)
    x = torch.tensor([1.0, 0.25], dtype=torch.float64)
    expected = float(td.MultivariateNormal(mu, scale_tril=factor).log_prob(x))
    data = {"mu": mu, "L": factor}
    run = program.run("p", data=data, sites={"x": x}, seed=0)
    assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)
    compiled = program.morphism.log_joint(_X, {**data, "x": x[None]})
    assert compiled.tolist() == pytest.approx([expected], rel=1e-12)


def test_its_latent_has_the_length_of_the_data() -> None:
    model = loads(_source("Real 1", "probs")).morphism
    data = {"alpha": torch.tensor([1.0, 2.0, 3.0]), "z": torch.tensor([0, 2, 2, 1])}
    registry = LatentRegistry.from_trace(model, trace(model, _X.float(), data))
    site = registry.sites["probs"]
    assert (site.constrained_dim, site.unconstrained_dim) == (3, 2)
    assert registry.total_unconstrained_dim == 2


def test_a_registry_without_a_run_is_refused() -> None:
    model = loads(_source("Real 1", "probs")).morphism
    with pytest.raises(ValueError, match="draws as many entries as its data give"):
        LatentRegistry.from_model(model, {"alpha", "z"})


def test_sampling_recovers_the_conjugate_posterior() -> None:
    """The posterior is Dirichlet at the prior's counts plus the classes'."""
    model = loads(_source("Real 1", "probs")).morphism
    alpha = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    z = torch.tensor([0, 2, 2, 1])
    torch.manual_seed(1)
    result = MCMC(NUTSKernel(), num_samples=1000, num_warmup=300, num_chains=1).run(
        model, _X, {"alpha": alpha, "z": z}
    )
    draws = result.samples["probs"].reshape(-1, 3)
    counts = alpha + torch.bincount(z, minlength=3)
    exact = td.Dirichlet(counts)
    assert torch.allclose(draws.mean(0), exact.mean.to(draws.dtype), atol=0.03)
    assert torch.allclose(draws.var(0), exact.variance.to(draws.dtype), atol=0.006)
