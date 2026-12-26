"""Fit a QVR model using the same inference APIs in CPython and the browser."""

import json

import torch
from quivers.dsl import loads
from quivers.inference import AutoNormalGuide, ELBO, MCMC, NUTSKernel, SVI


def experiment(source, observations, seed=42):
    """Compare a variational approximation with a chain for the slope b."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        program = loads(source)
        model = program.morphism
        data = {"x": torch.tensor([1.0, 2.0]), "y": torch.tensor(observations)}
        inputs = torch.zeros(1, 1)
        score = program.run("p", data=data, sites={"b": 1.0}).log_joint
        guide = AutoNormalGuide(model, observed_names={"y"})
        optimizer = torch.optim.Adam(guide.parameters(), lr=0.05)
        svi = SVI(model, guide, optimizer, ELBO(num_particles=4))
        losses = [float(svi.step(inputs, data)) for _ in range(101)]
        torch.manual_seed(seed + 1)
        chain = MCMC(
            kernel=NUTSKernel(step_size=0.2, max_tree_depth=5),
            num_warmup=60,
            num_samples=240,
            num_chains=1,
            init_strategy="zero",
        )
        result = chain.run(model, inputs, data)
        draws = result.samples["b"].flatten()
        mean = torch.stack([guide.rsample(inputs)["b"] for _ in range(512)]).mean()
        return {
            "score": float(score),
            "loss": losses,
            "variationalMean": float(mean.detach()),
            "posteriorMean": draws.mean().item(),
            "posteriorSD": draws.std().item(),
            "draws": draws.tolist(),
        }


def run_example(request):
    """Keep user input out of Python expressions."""
    params = json.loads(request)
    return json.dumps(experiment(**params), allow_nan=False)
