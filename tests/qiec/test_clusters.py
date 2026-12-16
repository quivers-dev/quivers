"""Connected components, cluster statistics, and cluster permutation tests.

The ``components`` kernel is compared with
``scipy.sparse.csgraph.connected_components`` on random graphs and with
``scipy.ndimage.label`` on grids; the ``std.clusters`` statistics with a
direct NumPy computation, TFCE with the definition MNE implements; and a
cluster-mass permutation test run by an experiment ``null`` clause with
``mne.stats.permutation_cluster_1samp_test`` over every sign flip.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import cast

import mne
import numpy as np
import pytest
import torch
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components

from quivers.experiments import plan_experiment, run_experiment
from quivers.incremental.store import ArtifactStore
from quivers.qiec.kernels.clusters import label_components
from quivers.qiec.serialization import JsonValue
from quivers.qiec.tensor_kernels import KernelAbort
from quivers.testing.runner import run_module


def _least_index_labels(
    mask: np.ndarray, source: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """The least-index labeling, from SciPy's components.

    Parameters
    ----------
    mask : numpy.ndarray
        Booleans of shape ``(N,)``.
    source, target : numpy.ndarray
        Edge endpoints.

    Returns
    -------
    numpy.ndarray
        Each masked node's least component index, other nodes their own.
    """
    nodes = len(mask)
    keep = mask[source] & mask[target]
    graph = sparse.coo_matrix(
        (np.ones(int(keep.sum())), (source[keep], target[keep])), shape=(nodes, nodes)
    )
    count, labels = connected_components(graph, directed=False)
    least = np.full(count, nodes)
    np.minimum.at(least, labels, np.arange(nodes))
    return np.where(mask, least[labels], np.arange(nodes))


@pytest.mark.parametrize("seed", range(6))
def test_components_match_scipy_on_random_graphs(seed: int) -> None:
    rng = np.random.default_rng(seed)
    nodes = int(rng.integers(1, 400))
    edges = int(rng.integers(0, 3 * nodes))
    source = rng.integers(0, nodes, edges)
    target = rng.integers(0, nodes, edges)
    mask = rng.random((5, nodes)) < rng.uniform(0.2, 0.9)
    labels = label_components(
        torch.tensor(mask), torch.tensor(source), torch.tensor(target)
    )
    assert labels.dtype == torch.int64 and labels.shape == (5, nodes)
    for row in range(5):
        expected = _least_index_labels(mask[row], source, target)
        assert np.array_equal(labels[row].numpy(), expected)


def test_components_match_ndimage_on_a_grid() -> None:
    rows, columns = 40, 60
    index = np.arange(rows * columns).reshape(rows, columns)
    source = np.concatenate([index[:, :-1].ravel(), index[:-1, :].ravel()])
    target = np.concatenate([index[:, 1:].ravel(), index[1:, :].ravel()])
    rng = np.random.default_rng(3)
    # near the percolation threshold, clusters are long and winding
    mask = rng.random((rows, columns)) < 0.59
    labels = label_components(
        torch.tensor(mask.ravel()), torch.tensor(source), torch.tensor(target)
    ).numpy()
    reference, count = cast(tuple[np.ndarray, int], ndimage.label(mask))
    # the same partition: each ndimage cluster is one label, and back
    flat = reference.ravel()
    pairs = {(int(a), int(b)) for a, b in zip(flat[mask.ravel()], labels[mask.ravel()])}
    assert len(pairs) == count == len({b for _, b in pairs})


def test_shared_components_with_strided_masks_and_repeated_edges() -> None:
    source = np.array([4, 1, 4, 2, 1, 4, 6, 2, 2, 4, 6])
    target = np.array([1, 0, 1, 2, 2, 3, 5, 6, 1, 7, 3])
    mask = np.array(
        [
            [False, False, False, False, False, False, False, False],
            [True, False, False, False, False, True, False, False],
            [True, True, True, True, True, True, True, True],
            [True, False, True, False, True, True, True, False],
        ]
    )
    strided = torch.from_numpy(np.asfortranarray(mask))
    labels = label_components(
        strided, torch.from_numpy(source), torch.from_numpy(target)
    )
    expected = np.stack([_least_index_labels(row, source, target) for row in mask])
    np.testing.assert_array_equal(labels.numpy(), expected)


def test_components_batch_edges_with_the_mask() -> None:
    mask = torch.tensor([[True, True, True], [True, True, True]])
    source = torch.tensor([[0], [1]])
    target = torch.tensor([[1], [2]])
    labels = label_components(mask, source, target)
    assert labels.tolist() == [[0, 0, 2], [0, 1, 1]]


def test_components_without_edges_label_every_node_itself() -> None:
    labels = label_components(
        torch.tensor([True, False, True]),
        torch.zeros(0, dtype=torch.int64),
        torch.zeros(0, dtype=torch.int64),
    )
    assert labels.tolist() == [0, 1, 2]


def test_components_refuse_an_edge_outside_the_nodes() -> None:
    with pytest.raises(KernelAbort, match="between the 3 nodes") as caught:
        label_components(
            torch.tensor([True, True, True]), torch.tensor([0]), torch.tensor([3])
        )
    assert caught.value.code == "cluster:edge-range"


def _run(tmp_path: Path, text: str) -> list[str]:
    path = tmp_path / "module.qvr"
    path.write_text(text)
    report = run_module(path)
    assert report.error == "" or report.results == (), report.error
    return [report.error] if report.error else [r.status for r in report.results]


def test_components_refuse_a_real_mask(tmp_path: Path) -> None:
    (error,) = _run(
        tmp_path,
        """define bad() : Int[Fin 2] !{} =
    return connected_components([1.0, 0.0], [0], [1])

test "bad" [numbers=float64] =
    expect bad() == [0, 1]
""",
    )
    assert "connected_components takes a Bool mask" in error


def test_components_refuse_mismatched_edge_axes(tmp_path: Path) -> None:
    (error,) = _run(
        tmp_path,
        """define bad() : Int[Fin 2] !{} =
    return connected_components([true, true], [0, 1], [1])

test "bad" [numbers=float64] =
    expect bad() == [0, 0]
""",
    )
    assert "one edge axis" in error


def _tfce_reference(
    stat: np.ndarray,
    heights: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    e_power: float,
    h_power: float,
) -> np.ndarray:
    """TFCE as MNE's ``_find_clusters`` accumulates it, written directly.

    Parameters
    ----------
    stat : numpy.ndarray
        The statistic at each node.
    heights : numpy.ndarray
        Increasing thresholds.
    source, target : numpy.ndarray
        Edge endpoints.
    e_power, h_power : float
        The extent and height powers.

    Returns
    -------
    numpy.ndarray
        The enhanced statistic.
    """
    scores = np.zeros_like(stat)
    previous = 0.0
    for height in heights:
        mask = stat > height
        labels = _least_index_labels(mask, source, target)
        extent = np.bincount(labels[mask], minlength=len(stat))
        scores[mask] += (
            (height - previous) * height**h_power * extent[labels[mask]] ** e_power
        )
        previous = height
    return scores


def test_cluster_statistics_and_tfce_match_direct_computations(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(8)
    nodes, edges = 30, 45
    stat = rng.normal(1.0, 1.5, nodes).round(4)
    source = rng.integers(0, nodes, edges)
    target = rng.integers(0, nodes, edges)
    heights = np.arange(1, 13) * 0.4
    labels = _least_index_labels(stat > 0.8, source, target)
    mask = stat > 0.8
    mass = np.bincount(labels[mask], weights=stat[mask], minlength=nodes)
    tfce = _tfce_reference(stat, heights, source, target, 0.5, 2.0)

    def vector(values: np.ndarray) -> str:
        return json.dumps([float(v) for v in values])

    def ints(values: np.ndarray) -> str:
        return json.dumps([int(v) for v in values])

    text = f"""import std.clusters
open std.clusters

define stat() : Real[Fin {nodes}] !{{}} =
    return {vector(stat)}

define src() : Int[Fin {edges}] !{{}} =
    return {ints(source)}

define dst() : Int[Fin {edges}] !{{}} =
    return {ints(target)}

define labelled() : Int[Fin {nodes}] !{{}} =
    let s <- stat()
    let a <- src()
    let b <- dst()
    let l <- clusters[{nodes}, {edges}](s, 0.8, a, b)
    return l

define heaviest() : Real !{{}} =
    let s <- stat()
    let a <- src()
    let b <- dst()
    let m <- max_cluster_mass[{nodes}, {edges}](s, 0.8, a, b)
    return m

define enhanced() : Real[Fin {nodes}] !{{}} =
    let s <- stat()
    let a <- src()
    let b <- dst()
    let t <- tfce[{nodes}, {edges}, {len(heights)}](s, {vector(heights)}, a, b, 0.5, 2.0)
    return t

test "clusters" [numbers=float64] =
    expect labelled() == {ints(labels)}
    expect heaviest() == {float(mass.max())} within 1e-12
    expect enhanced() == {vector(tfce)} within 1e-9
"""
    assert _run(tmp_path, text) == ["passed"]


def _cluster_project(
    root: Path, x: np.ndarray, source: np.ndarray, target: np.ndarray
) -> Path:
    subjects, nodes = x.shape
    edges = len(source)
    (root / ".qvr").mkdir(parents=True, exist_ok=True)
    (root / "x.json").write_text(json.dumps(x.tolist()))
    (root / "source.json").write_text(json.dumps(source.tolist()))
    (root / "target.json").write_text(json.dumps(target.tolist()))
    module = root / "model.qvr"
    module.write_text(
        f"""import std.resampling
import std.clusters
open std.resampling
open std.clusters

export define keep(x : Real[Fin {subjects}, Fin {nodes}], source : Int[Fin {edges}], target : Int[Fin {edges}]) : Real !{{}} =
    return x[0, 0] * 0.0

export define t_values[n : Nat, d : Nat](x : Real[Fin n, Fin d], s : Real[Fin n]) : Real[Fin d] !{{}} =
    let z <- flip_rows[n, d](x, s)
    let m = mean(z, axis=0)
    let v = sum(square(z - outer(0.0 * s + 1.0, m)), axis=0) / (real(length(s)) - 1.0)
    return m / sqrt(v / real(length(s)))

export define masses[n : Nat, d : Nat, e : Nat](x : Real[Fin n, Fin d], s : Real[Fin n], threshold : Real, source : Int[Fin e], target : Int[Fin e]) : Real[Fin d] !{{}} =
    let t <- t_values[n, d](x, s)
    let m <- node_cluster_mass[d, e](t, threshold, source, target)
    return m

experiment clustered
    program keep
    data x <- "x.json"
    data source <- "source.json"
    data target <- "target.json"
    infer sample
    seed 1
    let flips <- sign_flips[{subjects}]()
    null mass over g in flips <- masses[{subjects}, {nodes}, {edges}](x, g, 2.0, source, target)
"""
    )
    return module


def test_cluster_permutation_test_matches_mne(tmp_path: Path) -> None:
    subjects, times, channels = 7, 12, 4
    rng = np.random.default_rng(21)
    x = rng.normal(0.0, 1.0, (subjects, times, channels))
    x[:, 3:8, 1:3] += 1.4
    x = x.round(6)
    # MNE flattens (times, channels) with channels fastest; channels form
    # a path, and each node joins its channel at the next time
    adjacency = sparse.coo_matrix(
        (np.ones(channels - 1), (np.arange(channels - 1), np.arange(1, channels))),
        shape=(channels, channels),
    )
    adjacency = (adjacency + adjacency.T).tocoo()
    index = np.arange(times * channels).reshape(times, channels)
    source = np.concatenate([index[:, :-1].ravel(), index[:-1, :].ravel()])
    target = np.concatenate([index[:, 1:].ravel(), index[1:, :].ravel()])
    module = _cluster_project(tmp_path, x.reshape(subjects, -1), source, target)
    (run,) = run_experiment(
        plan_experiment(module), store=ArtifactStore.for_project(module)
    )
    record = cast(dict[str, JsonValue], json.loads(json.dumps(run.record)))
    outputs = cast(dict[str, JsonValue], record["outputs"])
    result = cast(
        dict[str, JsonValue], cast(dict[str, JsonValue], outputs["nulls"])["mass"]
    )
    t_obs, clusters, cluster_pv, h0 = mne.stats.permutation_cluster_1samp_test(
        x,
        threshold=2.0,
        n_permutations=2**subjects,
        tail=1,
        adjacency=adjacency,
        out_type="mask",
        verbose=False,
    )
    assert result["exact"] is True and result["elements"] == 2**subjects
    flat = x.reshape(subjects, -1)
    direct = []
    for signs in itertools.product((1.0, -1.0), repeat=subjects):
        z = flat * np.array(signs)[:, None]
        t = z.mean(axis=0) / (z.std(axis=0, ddof=1) / np.sqrt(subjects))
        mask = t > 2.0
        labels = _least_index_labels(mask, source, target)
        mass = np.bincount(labels[mask], weights=t[mask], minlength=len(t))
        direct.append(float(mass.max()) if mask.any() else 0.0)
    null = sorted(cast(list[float], result["null_max"]))
    assert null == pytest.approx(sorted(direct), rel=1e-9, abs=1e-12)
    # MNE's exact one-sample orders are the 2^n - 1 nonzero n-bit vectors
    # with a set bit keeping a subject's sign, so they hold the identity
    # (all bits set) and omit flipping every subject (no bit set); with
    # the identity it also prepends, its null is ours with the all-flipped
    # value replaced by the observed maximum
    observed_max = max(direct[0], 0.0)
    all_flipped = direct[-1]
    expected = sorted([*direct[:-1], observed_max])
    assert sorted(h0.tolist()) == pytest.approx(expected, rel=1e-9, abs=1e-12)
    p_fwe = np.array(cast(list[float], result["p_fwe"])).reshape(times, channels)
    observed = np.array(cast(list[float], result["observed"])).reshape(times, channels)
    assert len(clusters) > 0
    for cluster, p_value in zip(clusters, cluster_pv, strict=True):
        assert np.all(observed[cluster] == observed[cluster].flat[0])
        assert observed[cluster].flat[0] == pytest.approx(
            float(t_obs[cluster].sum()), rel=1e-9
        )
        mass = float(t_obs[cluster].sum())
        count = float(p_fwe[cluster].flat[0]) * 2**subjects
        assert np.all(p_fwe[cluster] == p_fwe[cluster].flat[0])
        adjusted = count - (all_flipped >= mass - 1e-9) + (observed_max >= mass - 1e-9)
        assert adjusted / 2**subjects == pytest.approx(float(p_value), abs=1e-12)
