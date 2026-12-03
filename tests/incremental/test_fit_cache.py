"""Fit and run caching: a hit is the stored result, and every key component counts."""

from __future__ import annotations

from collections.abc import Mapping
import pickle
from pathlib import Path
import re

import pytest
import torch

from quivers.family_catalog import FamilyCatalog
from quivers.incremental.fits import CachedRun, FitCache, FitCacheError
from quivers.incremental.identity import check_source
from quivers.incremental.store import ArtifactStore
from quivers.inference import MCMC, NUTSKernel
from quivers.modeling import MCMCMethod, Model, ModelFit, VariationalMethod
from quivers.qiec.content_hash import module_hashes
from quivers.qiec.families import FAMILIES
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.serialization import JsonValue

SOURCE = """\
define scale_by(b : Real, k : Real) : Real !{} =
    return b * k

object Row : FinSet _
object Out : Real 1
program regression(x : Real[Fin Row], y : Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let c <- scale_by(b, 2.0)
    let mu = c * x
    observe y : Row <- Normal(loc=mu, scale=1.0)
    return b
export regression
"""

DATA = {"x": torch.tensor([0.5, -1.0, 2.0]), "y": torch.tensor([-0.25, 0.5, 1.5])}
STEPS = 20
"""Optimization steps per fit: enough to move the guide off its initialization."""


def test_cached_run_keeps_mutable_json_data() -> None:
    entries: list[JsonValue] = [1]
    run = CachedRun(key="key", hit=True, payload={"entries": entries})
    original_hash = hash(run)

    assert run == run.with_(hit=True)
    assert run != run.with_(payload={"entries": [1]})
    entries.append(2)
    recovered = pickle.loads(pickle.dumps(run))
    assert recovered.payload == {"entries": [1, 2]}
    assert hash(run) == original_hash


def rename(source: str, mapping: Mapping[str, str]) -> str:
    return re.sub(
        r"\b[A-Za-z_][A-Za-z0-9_]*\b",
        lambda match: mapping.get(match.group(0), match.group(0)),
        source,
    )


def method(seed: int = 3, steps: int = STEPS) -> VariationalMethod:
    return VariationalMethod(num_steps=steps, seed=seed)


def state(fit: ModelFit) -> dict[str, torch.Tensor]:
    posterior = fit.posterior
    assert isinstance(posterior, torch.nn.Module)
    return dict(posterior.state_dict())


def assert_identical(first: ModelFit, second: ModelFit) -> None:
    left, right = state(first), state(second)
    assert left.keys() == right.keys()
    for name, value in left.items():
        assert torch.equal(value, right[name]), name
    assert first.losses == second.losses


@pytest.fixture
def cache(tmp_path: Path) -> FitCache:
    return FitCache(ArtifactStore(tmp_path / "cache"))


def test_a_hit_returns_the_identical_stored_fit(cache: FitCache) -> None:
    first = cache.fit(Model(SOURCE), DATA, method=method())
    second = cache.fit(Model(SOURCE), DATA, method=method())
    assert [event.hit for event in cache.log] == [False, True]
    assert second is not first
    assert_identical(first, second)


def test_model_fit_takes_a_cache(cache: FitCache) -> None:
    first = Model(SOURCE).fit(DATA, method=method(), cache=cache)
    second = Model(SOURCE).fit(DATA, method=method(), cache=cache)
    assert [event.hit for event in cache.log] == [False, True]
    assert_identical(first, second)


def test_renaming_a_used_declaration_reuses_the_fit(cache: FitCache) -> None:
    renamed = rename(
        SOURCE,
        {
            "scale_by": "multiply",
            "regression": "linear",
            "mu": "eta",
            "k": "multiplier",
        },
    )
    first = cache.fit(Model(SOURCE), DATA, method=method())
    reused = cache.fit(Model(renamed), DATA, method=method())
    assert [event.hit for event in cache.log] == [False, True]
    assert_identical(first, reused)
    fresh = Model(renamed).fit(DATA, method=method())
    assert_identical(fresh, reused)


def key_of(cache: FitCache, source: str, **changes: object) -> str:
    options: dict[str, object] = {"method": method(), "seed": 0, "prior_seed": 1}
    options.update(changes)
    data = options.pop("data", DATA)
    assert isinstance(data, dict)
    return cache.fit_key(Model(source), data, **options).digest()  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("component", "source", "changes"),
    [
        ("entry", SOURCE.replace("scale_by(b, 2.0)", "scale_by(b, 3.0)"), {}),
        ("source", SOURCE.replace("object Out : Real 1", "object Out : Real 2"), {}),
        ("names", rename(SOURCE, {"b": "beta"}), {}),
        ("data", SOURCE, {"data": {**DATA, "y": torch.tensor([-0.25, 0.5, 1.75])}}),
        ("configuration", SOURCE, {"method": method(steps=STEPS + 1)}),
        ("method seed", SOURCE, {"method": method(seed=4)}),
        ("compilation seed", SOURCE, {"seed": 1}),
        ("prior seed", SOURCE, {"prior_seed": 2}),
        ("prior sampling", SOURCE, {"sample_prior": "yes"}),
    ],
)
def test_each_key_component_invalidates(
    cache: FitCache, component: str, source: str, changes: dict[str, object]
) -> None:
    assert key_of(cache, source, **changes) != key_of(cache, SOURCE), component


def test_the_core_component_sees_an_object_size() -> None:
    changed = SOURCE.replace("object Out : Real 1", "object Out : Real 2")
    core = [
        module_hashes(check_source(text.encode(), module_name="m", file_path="m.qvr"))
        for text in (SOURCE, changed)
    ]
    assert core[0].module != core[1].module
    assert (
        core[0].declaration("object", "Out").hash
        != core[1].declaration("object", "Out").hash
    )


def test_another_engine_never_reuses_a_fit(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    ours, theirs = FitCache(store), FitCache(store, engine="another engine")
    ours.fit(Model(SOURCE), DATA, method=method())
    theirs.fit(Model(SOURCE), DATA, method=method())
    assert [event.hit for event in (*ours.log, *theirs.log)] == [False, False]
    assert key_of(ours, SOURCE) != key_of(theirs, SOURCE)


def test_a_changed_component_refits(cache: FitCache) -> None:
    cache.fit(Model(SOURCE), DATA, method=method())
    cache.fit(Model(SOURCE), DATA, method=method(seed=4))
    assert [event.hit for event in cache.log] == [False, False]


def test_an_unseeded_method_is_refused(cache: FitCache) -> None:
    unseeded = MCMCMethod(
        sampler=MCMC(NUTSKernel(), num_warmup=2, num_samples=2, seed=None)
    )
    with pytest.raises(FitCacheError, match="declares no seed"):
        cache.fit(Model(SOURCE), DATA, method=unseeded)


def test_native_family_implementations_are_refused(cache: FitCache) -> None:
    catalog = FamilyCatalog().with_family(
        FAMILIES["Normal"].with_(name="UserNormal", targets={}),
        lambda parameters: torch.distributions.Normal(
            parameters["loc"], parameters["scale"]
        ),
    )
    with pytest.raises(FitCacheError, match="native family"):
        cache.fit_key(Model(SOURCE, families=catalog), DATA, method=method())


def test_a_run_is_reused_and_keyed_by_its_sites(cache: FitCache) -> None:
    module = check_source(SOURCE.encode(), module_name="m", file_path="m.qvr")
    first = cache.run(module, "scale_by", [1.5, 2.0], seed=0)
    second = cache.run(module, "scale_by", [1.5, 2.0], seed=0)
    assert (first.hit, second.hit) == (False, True)
    assert first.payload == second.payload
    third = cache.run(module, "scale_by", [1.5, 4.0], seed=0)
    assert not third.hit and third.payload != first.payload
    data = {"x": DATA["x"], "y": DATA["y"]}
    held = cache.run_key(
        module, "regression", data=data, sites={"b": torch.tensor(0.3)}, seed=0
    )
    moved = cache.run_key(
        module, "regression", data=data, sites={"b": torch.tensor(0.4)}, seed=0
    )
    free = cache.run_key(module, "regression", data=data, seed=0)
    assert len({held.digest(), moved.digest(), free.digest()}) == 3


def test_a_run_without_a_seed_is_refused(cache: FitCache) -> None:
    module = check_source(SOURCE.encode(), module_name="m", file_path="m.qvr")
    with pytest.raises(FitCacheError, match="without a seed"):
        cache.run(module, "scale_by", [1.5, 2.0])


def test_an_unknown_site_is_refused(cache: FitCache) -> None:
    module = check_source(SOURCE.encode(), module_name="m", file_path="m.qvr")
    with pytest.raises(FitCacheError, match="no site"):
        cache.run_key(module, "regression", sites={"nope": torch.tensor(0.0)}, seed=0)


def test_the_number_domain_is_part_of_a_run_key(cache: FitCache) -> None:
    module = check_source(SOURCE.encode(), module_name="m", file_path="m.qvr")
    floating = cache.run_key(module, "scale_by", [1.5, 2.0], seed=0)
    exact = cache.run_key(
        module, "scale_by", [1.5, 2.0], seed=0, numbers=NumberDomain.exact()
    )
    assert floating.digest() != exact.digest()
