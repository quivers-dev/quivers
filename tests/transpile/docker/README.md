# Docker images for the transpile numeric-equivalence tier

QVR has eleven named transpilation targets: Pyro, NumPyro, PyMC,
Edward2, Turing, Gen, WebPPL, Church, Stan, BUGS, and JAGS. These images test
the part of each target's declared capability boundary that can be executed in
CI. They do not widen that boundary: `qvr check --target TARGET` remains the
source-level gate for a reachable QIEC computation graph.

Tier 3 of the transpile test suite runs each backend's transpiled
output through the real target runtime to verify
[log-density equivalence][tests.transpile._equivalence.assert_log_density_match]
with the QVR-source reference. Each runtime lives in its own pinned
image; the test harness shells out to `docker run --rm -v
$tmp:/io <image> <script.py>` and reads the result back through a
JSON file under the bind-mounted scratch directory.

## Build

```sh
./build.sh
```

Builds every image. Idempotent: rebuilding with no changes is a
cache hit; first build takes 5–20 minutes depending on bandwidth
(cmdstan in particular bootstraps a C++ install).

## Images

| Image tag | Backends served | Runtime |
|---|---|---|
| `panproto-test-stan` | stan | cmdstanpy + stanc3 |
| `panproto-test-numpyro` | numpyro | numpyro + jax |
| `panproto-test-pyro` | pyro | pyro-ppl + torch |
| `panproto-test-pymc` | pymc | pymc + pytensor |
| `panproto-test-edward2` | edward2 | tensorflow_probability.edward2 |
| `panproto-test-julia` | turing, gen | julia + Turing.jl + Gen.jl + FFTW.jl |
| `panproto-test-node` | webppl | node + webppl CLI |
| `panproto-test-jags` | jags | jags + pyjags |
| `panproto-test-bugs` | bugs | jags + pyjags (BUGS-syntax) |

Church has no Tier-3 image: no maintained interpreter exposes a
programmable joint log-density for a `(sample, observe)` program.

The eight runtime-ABI targets (Pyro, NumPyro, PyMC, Edward2, Turing, Gen,
WebPPL, and Church) can lower reachable QIEC computations. Stan accepts closed
monomorphic effect-free scalar functions; BUGS and JAGS accept their measured
program subset. Unsupported calls, effects, handlers, or value forms must fail
with a stable capability diagnostic before a probe is launched.

## Test gating

Tests use `@pytest.mark.requires_image("panproto-test-<runtime>")`
(see `tests/transpile/conftest.py`). The session fixture starts
Docker when necessary and builds any missing required images.
Set `QUIVERS_SKIP_DOCKER=1` to opt out; marked tests then report
the missing image during setup.

## I/O contract (per-backend script)

Each probe under `tests/transpile/probes/_scripts/` is copied into
the container at run time. Python backends use `<backend>.py`;
Gen and Turing use `.jl` scripts. The probe reads:

- `/io/source.<ext>` — transpiled source bytes
- `/io/points.json` — list of points (`[{params: {...}, data: {...}}, ...]`)

and writes:

- `/io/result.json` — `{"log_densities": [...]}` with one value per
  input point (same order).
