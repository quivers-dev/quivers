"""A masked program runs alike on every handler-frame target.

In `caller`, generic code installs `late_half` around a function it was given,
and the function's request tunnels past that handler to `tenth`, so the
computation answers 5 (``8 / 2 + 10 / 10``). The program observes the data
around ``a + caller()``. Each of the eight targets whose runtime renders handler
frames runs the emitted program in its probe container (Church through its
Scheme probe), and its log-density at clamped points must equal the reference
machine's. The mutation control removes the skip a mask frame adds from the
emitted runtime: the generic handler then intercepts the caller's request, the
computation answers 9 (``8 / 2 + 10 / 2``), and the target's log-density
matches the reference with 9 in its place and not the masked program.
"""

from __future__ import annotations

import pathlib

import pytest

from quivers.dsl.parser import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.program_runtime import run_program
from quivers.transpile import transpile
from tests.transpile import _docker, _equivalence
from tests.transpile.probes import _protocol
from tests.transpile.probes.church import ChurchProbe
from tests.transpile.test_numeric_equivalence import _BACKENDS_WITH_IMAGES

_SOURCE = """\
# A program whose observation reads a computation in which generic code
# installs a handler around a function it was given: the caller's request
# tunnels past that handler, so the computation answers 5, not 9.
object Obs : FinSet 4

effect Robust
    shrink : Real -> Real

instance robust : Robust
instance random : Random
instance score : Score

handler late_half for Robust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shrink(x : Real) resumes 1 =>
        let answer <- resume(0.5 * x)
        return answer

handler tenth for Robust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shrink(x : Real) resumes 1 =>
        resume(0.1 * x)

define generic(f : Real -> Real !{| rho}) : Real !{| rho} =
    handle robust with late_half in
        let own <- perform robust.shrink(8.0)
        let theirs <- f(10.0)
        return own + theirs

define shrunk(x : Real) : Real !{robust} =
    perform robust.shrink(x)

define caller() : Real !{} =
    handle robust with tenth in
        generic(shrunk)

object Values : Real 1

program prog : Obs -> Values
    let a <- sample Normal(loc=0.0, scale=1.0)
    let m <- caller()
    let c = a + m
    observe y : Obs <- Normal(loc=c, scale=0.5)
    return a
export prog
"""

_INTERCEPTED = _SOURCE.replace("    let m <- caller()\n", "    let m = 9.0\n")

_DATA: dict[str, list[float]] = {"y": [5.1, 4.9, 5.0, 5.2]}
_CONTAINER_TARGETS = (
    "pyro",
    "numpyro",
    "pymc",
    "edward2",
    "turing",
    "gen",
    "webppl",
)

#: The line of each emitted runtime that adds the mask's skip, and the line
#: that leaves the request unmarked.
_SKIP = {
    "py": (
        'request = {**request, "skip": request.get("skip", 0) + 1}',
        "request = request",
    ),
    "js": (
        "{ skip: (comp.request.skip || 0) + 1 }",
        "{}",
    ),
    "jl": (
        'request["skip"] = get(request, "skip", 0) + 1',
        'request["skip"] = get(request, "skip", 0)',
    ),
    "scm": (
        '(+ (_qvr-qiec-get request "skip" 0) 1)',
        '(_qvr-qiec-get request "skip" 0)',
    ),
}


def _points() -> list[_protocol.Point]:
    """The clamped points: a grid over the latent location."""
    grids = _equivalence.deterministic_grid(
        {"a": (-1.0, 1.0)}, points_per_axis=4, cap=4
    )
    points: list[_protocol.Point] = []
    for grid in grids:
        params: dict[str, float | int | list[float] | list[int]] = dict(grid)
        data: dict[str, float | int | list[float] | list[int]] = dict(_DATA)
        points.append(_protocol.Point(params=params, data=data))
    return points


def _reference(source: str, points: list[_protocol.Point]) -> list[float]:
    """The reference machine's joint at each point."""
    module = lower_qvr_to_qiec(parse(source), file_path="masked.qvr")
    return [
        float(
            run_program(
                module,
                "prog",
                data={"y": tuple(_DATA["y"])},
                sites=dict(point.params),
            ).log_joint
        )
        for point in points
    ]


def _unmasked(source: bytes, ext: str) -> bytes:
    """The emitted program with the mask frame's skip removed."""
    text = source.decode("utf-8")
    marked, unmarked = _SKIP[ext]
    assert text.count(marked) == 1, f"the {ext} runtime's mask skip moved"
    return text.replace(marked, unmarked).encode("utf-8")


def _run(backend: str, source: bytes, scratch: pathlib.Path) -> list[float]:
    """The target's joint at each point, run in its probe container."""
    image, ext, script_name = _BACKENDS_WITH_IMAGES[backend]
    if not _docker.probe_available(image):
        raise RuntimeError(f"docker image {image!r} not available")
    script = pathlib.Path(__file__).parent / "probes" / "_scripts" / script_name
    raw = _docker.run_probe(
        image=image,
        script=script,
        source=source,
        source_ext=ext,
        points=[{"params": pt.params, "data": pt.data} for pt in _points()],
        scratch=scratch,
    )
    return [float(value) for value in raw["log_densities"]]


def _emitted(backend: str) -> bytes:
    """The target's program for the masked source."""
    emitted = transpile(parse(_SOURCE), target=backend)
    return emitted if isinstance(emitted, bytes) else emitted.encode("utf-8")


def _assert_distinct_references() -> tuple[list[float], list[float]]:
    """The masked and intercepted references, which must differ."""
    points = _points()
    masked = _reference(_SOURCE, points)
    intercepted = _reference(_INTERCEPTED, points)
    assert all(abs(a - b) > 1.0 for a, b in zip(masked, intercepted, strict=True))
    return masked, intercepted


@pytest.mark.parametrize("backend", _CONTAINER_TARGETS)
def test_a_masked_program_matches_the_reference_machine(
    backend: str, scratch: pathlib.Path
) -> None:
    masked, _ = _assert_distinct_references()
    _equivalence.assert_log_density_match(
        masked,
        _run(backend, _emitted(backend), scratch / backend),
        owed=0.0,
        atol=_equivalence.adaptive_atol(n_obs=len(_DATA["y"])),
        context=f"{backend}@masked",
    )


@pytest.mark.parametrize("backend", _CONTAINER_TARGETS)
def test_without_the_mask_skip_the_target_intercepts(
    backend: str, scratch: pathlib.Path
) -> None:
    _, intercepted = _assert_distinct_references()
    _, ext, _ = _BACKENDS_WITH_IMAGES[backend]
    _equivalence.assert_log_density_match(
        intercepted,
        _run(backend, _unmasked(_emitted(backend), ext), scratch / backend),
        owed=0.0,
        atol=_equivalence.adaptive_atol(n_obs=len(_DATA["y"])),
        context=f"{backend}@unmasked",
    )


@pytest.mark.requires_probe("church")
def test_church_runs_a_masked_program(scratch: pathlib.Path) -> None:
    masked, intercepted = _assert_distinct_references()
    points = _points()
    emitted = _emitted("church")
    result = ChurchProbe().evaluate(emitted, "masked", points, scratch=scratch / "m")
    _equivalence.assert_log_density_match(
        masked,
        result.log_densities,
        owed=0.0,
        atol=_equivalence.adaptive_atol(n_obs=len(_DATA["y"])),
        context="church@masked",
    )
    unmasked = ChurchProbe().evaluate(
        _unmasked(emitted, "scm"), "masked", points, scratch=scratch / "u"
    )
    _equivalence.assert_log_density_match(
        intercepted,
        unmasked.log_densities,
        owed=0.0,
        atol=_equivalence.adaptive_atol(n_obs=len(_DATA["y"])),
        context="church@unmasked",
    )
