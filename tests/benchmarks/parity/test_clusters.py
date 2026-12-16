"""Parity of cluster permutation inference: a sign-flip null of cluster masses.

The null clause of an experiment evaluates a one-sample cluster statistic
at 1000 random sign flips of 20 subjects' difference waves over 64 channels
and 500 times. At each flip the statistic forms the t-value of every
(time, channel) node, keeps the nodes above a threshold, labels the
connected components of the kept nodes over a spatiotemporal adjacency
(each channel joined to four neighbours, each time to the next), sums the
t-values of each cluster, and keeps the largest cluster mass of the flip,
the null of the family-wise cluster test. This is the cluster-based permutation test of
Maris and Oostenveld (2007), [doi:10.1016/j.jneumeth.2007.03.024](https://doi.org/10.1016/j.jneumeth.2007.03.024).

The reference is the computation as MNE-Python's
``permutation_cluster_1samp_test`` performs it: the t-values of every flip
at once from the sign matrix, then, flip by flip, SciPy's
``connected_components`` over the adjacency restricted to the supra-threshold
nodes and a weighted ``bincount`` of the t-values by label. It flips the
same signs, drawn from the experiment's seeded stream.

Each evaluation of the null takes seconds at this size, so the case takes
five pairs of repeats rather than the default.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components
import torch

from quivers.experiments import plan_experiment
from quivers.experiments.plan import ExperimentPlan
from quivers.experiments.resampling import run_null
from quivers.inference.pathfinder import stream
from quivers.qiec.entries import HostValue
from quivers.qiec.execution import run_named
from tests.benchmarks.parity.harness import Inputs, ParityRecorder, Tolerance

pytestmark = pytest.mark.perf

SUBJECTS = 20
TIMES = 500
CHANNELS = 64
NODES = TIMES * CHANNELS
DRAWS = 1000
THRESHOLD = 2.1
"""About the two-sided 0.05 quantile of a t distribution with 19 degrees of freedom."""
SEED = 1
EFFECT = 0.9
"""The mean added to a block of times and channels, so the observed data hold a cluster."""


def _edges() -> tuple[np.ndarray, np.ndarray]:
    """The spatiotemporal adjacency of the (time, channel) nodes.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The source and target node of each edge, node ``t * CHANNELS + c``:
        each channel joined to the next and the one after on a ring at
        every time, and each node joined to its channel at the next time.
    """
    pairs = sorted(
        {(c, (c + 1) % CHANNELS) for c in range(CHANNELS)}
        | {(c, (c + 2) % CHANNELS) for c in range(CHANNELS)}
    )
    near = np.array([a for a, _ in pairs])
    far = np.array([b for _, b in pairs])
    index = np.arange(NODES).reshape(TIMES, CHANNELS)
    source = np.concatenate([index[:, near].ravel(), index[:-1, :].ravel()])
    target = np.concatenate([index[:, far].ravel(), index[1:, :].ravel()])
    return source, target


def _inputs() -> dict[str, torch.Tensor]:
    """The subjects' difference waves and the adjacency.

    Returns
    -------
    dict[str, torch.Tensor]
        ``x`` (subjects x nodes, float64, unit normal noise with an effect
        on times 200 to 259 and channels 10 to 19) and the edges' ``source``
        and ``target`` nodes (int64).
    """
    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn(SUBJECTS, TIMES, CHANNELS, generator=generator, dtype=torch.float64)
    x[:, 200:260, 10:20] += EFFECT
    source, target = _edges()
    return {
        "x": x.reshape(SUBJECTS, NODES),
        "source": torch.from_numpy(source),
        "target": torch.from_numpy(target),
    }


def _source(edges: int) -> str:
    """The experiment declaring the null.

    Parameters
    ----------
    edges : int
        The number of edges of the adjacency.

    Returns
    -------
    str
        The module: a statistic computing the largest cluster mass, and an
        experiment whose null flips the subjects' signs. The statistic
        forms the flipped mean as a product with the signs and the variance
        from the sum of squares, which a flip leaves unchanged.
    """
    return f"""import std.resampling
import std.clusters
open std.resampling
open std.clusters

export define keep(x : Real[Fin {SUBJECTS}, Fin {NODES}], source : Int[Fin {edges}], target : Int[Fin {edges}]) : Real !{{}} =
    return x[0, 0] * 0.0

export define masses[n : Nat, d : Nat, e : Nat](x : Real[Fin n, Fin d], s : Real[Fin n], threshold : Real, source : Int[Fin e], target : Int[Fin e]) : Real !{{}} =
    let count = real(length(s))
    let m = matmul(s, x) / count
    let v = (sum(square(x), axis=0) - count * square(m)) / (count - 1.0)
    let t = m / sqrt(v / count)
    let c <- max_cluster_mass[d, e](t, threshold, source, target)
    return c

experiment clustered
    program keep
    data x <- "x.json"
    data source <- "source.json"
    data target <- "target.json"
    infer sample
    seed {SEED}
    let flips <- sign_flips[{SUBJECTS}]()
    null mass(draws = {DRAWS}) over g in flips <- masses[{SUBJECTS}, {NODES}, {edges}](x, g, {THRESHOLD}, source, target)
"""


type Null = tuple[ExperimentPlan, HostValue]
"""The planned experiment and the group its null ranges over: the value of
the experiment's ``let flips``, which the runner prepares once before the
null."""


@pytest.fixture(scope="module")
def null(tmp_path_factory: pytest.TempPathFactory) -> Null:
    """The experiment, planned once, with its group prepared.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        The source of the experiment's directory.

    Returns
    -------
    Null
        The plan and the group of sign flips.
    """
    root = tmp_path_factory.mktemp("clusters")
    inputs = _inputs()
    for name, value in inputs.items():
        (root / f"{name}.json").write_text(json.dumps(value.tolist()))
    path: Path = root / "model.qvr"
    path.write_text(_source(int(inputs["source"].shape[0])))
    plan = plan_experiment(path)
    (stage,) = plan.preparation
    group = run_named(plan.module, stage.entry, (), record_trace=False).value
    return plan, cast(HostValue, group)


def _reference(inputs: Inputs) -> torch.Tensor:
    """The largest cluster mass at each flip, as MNE-Python computes it.

    Parameters
    ----------
    inputs : Inputs
        The difference waves and the adjacency.

    Returns
    -------
    torch.Tensor
        The null's maxima, one per flip, float64.
    """
    x = inputs["x"].numpy()
    source = inputs["source"].numpy()
    target = inputs["target"].numpy()
    uniforms = torch.rand(
        DRAWS, SUBJECTS, generator=stream(SEED, 0), dtype=torch.float64
    ).numpy()
    signs = np.where(uniforms < 0.5, -1.0, 1.0)
    # every flip's t-values at once: the flipped mean and the sum of squares,
    # which a sign flip leaves unchanged
    means = signs @ x / SUBJECTS
    squares = (x * x).sum(axis=0)
    variances = (squares - SUBJECTS * means * means) / (SUBJECTS - 1)
    t = means / np.sqrt(variances / SUBJECTS)
    maxima = np.empty(DRAWS)
    for draw in range(DRAWS):
        values = t[draw]
        kept = values > THRESHOLD
        joined = kept[source] & kept[target]
        graph = sparse.coo_matrix(
            (np.ones(int(joined.sum())), (source[joined], target[joined])),
            shape=(NODES, NODES),
        ).tocsr()
        count, labels = connected_components(graph, directed=False)
        mass = np.bincount(labels[kept], weights=values[kept], minlength=count)
        maxima[draw] = mass[labels[kept]].max() if kept.any() else 0.0
    return torch.from_numpy(maxima)


def _qvr(null: Null, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """The largest cluster mass at each flip, from the experiment's null.

    Parameters
    ----------
    null : Null
        The planned experiment and its group.
    inputs : Mapping[str, torch.Tensor]
        The difference waves and the adjacency, bound to the experiment's
        data.

    Returns
    -------
    torch.Tensor
        The null's maxima, one per flip, float64.
    """
    plan, group = null
    (item,) = plan.nulls
    scope: dict[str, HostValue] = {**inputs, "flips": group}
    result = run_null(plan.module, item, scope)
    return torch.tensor(result["null_max"], dtype=torch.float64)


def test_cluster_mass_sign_flip_null(null: Null, parity: ParityRecorder) -> None:
    """The null's cluster-mass maxima agree with MNE's and keep pace.

    Parameters
    ----------
    null : Null
        The planned experiment and its group.
    parity : ParityRecorder
        The parity recorder.
    """
    parity.check(
        "cluster_mass_sign_flip_null",
        qvr=lambda inputs: _qvr(null, inputs),
        reference=_reference,
        inputs=_inputs(),
        sizes=f"{SUBJECTS} subjects, {TIMES} times x {CHANNELS} channels, "
        f"{DRAWS} sign flips, float64",
        tolerance=Tolerance(rtol=1e-10, atol=1e-10),
        varying=("x",),
        min_pairs=5,
    )
