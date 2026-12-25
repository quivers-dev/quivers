"""Docker container driver for out-of-process probes.

Each Tier-3 probe runs in its own pinned image, invoked once per
``(fixture, point_set)``. The driver here centralises the bind-mount
+ argv shape so per-backend probes only need to specify the image
tag and their entrypoint script.

The host's `docker` CLI is the dependency. When `docker` is not on
PATH or the host daemon is not running, [`docker_available`][.]
returns False and the calling test should `pytest.skip`.

Each image carries a corresponding script under
[`tests/transpile/probes/_scripts/<backend>.py`][tests.transpile.probes._scripts]
that reads `/io/source.<ext>`, `/io/points.json`, and emits
`/io/result.json` (a JSON object with one ``log_densities`` key).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
from collections.abc import Mapping

from quivers.transpile.plan import target_name
from tests.transpile._container import probe_command


#: Whether the daemon has answered once this process; a daemon that has
#: answered is not asked again, so a slow `docker info` under the load of
#: the probe containers cannot read as an absent daemon mid-session.
_DAEMON_ANSWERED = False

#: The image tags found present this process; an image does not vanish
#: mid-session, so a slow `docker images` under load cannot read as an
#: absent image once the image has been seen.
_IMAGES_SEEN: set[str] = set()


def docker_available() -> bool:
    """True iff the `docker` CLI is on PATH and the daemon answers `docker info`.

    Returns
    -------
    bool
        Whether the daemon is reachable; once it has answered, True for
        the rest of the process.
    """
    global _DAEMON_ANSWERED
    if _DAEMON_ANSWERED:
        return True
    if shutil.which("docker") is None:
        return False
    try:
        completed = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired, OSError:
        return False
    _DAEMON_ANSWERED = completed.returncode == 0
    return _DAEMON_ANSWERED


#: Environment variable naming the images a run needs, separated by
#: spaces, when its tests use only some of them.
PROBE_IMAGES_ENV = "QUIVERS_PROBE_IMAGES"

#: What an image's tag adds to its name.
IMAGE_PREFIX = "panproto-test-"


def named_image_tags() -> tuple[str, ...] | None:
    """The tags of the images the run names.

    Returns
    -------
    tuple[str, ...] | None
        The tags `PROBE_IMAGES_ENV` names, or ``None`` when it is unset.
    """
    named = os.environ.get(PROBE_IMAGES_ENV)
    if named is None:
        return None
    return tuple(f"{IMAGE_PREFIX}{image}" for image in named.split())


def browser_probe(tag: str) -> str | None:
    """Resolve the existing probe script for an installed browser runtime."""
    if sys.platform != "emscripten":
        return None
    from importlib.util import find_spec

    if tag == "panproto-test-node":
        import js

        if hasattr(js, "runWebPPL"):
            return "webppl.py"
    for module in ("pyro", "pymc"):
        if tag == f"panproto-test-{module}" and find_spec(module) is not None:
            return f"{module}.py"
    return None


def _external(tag: str) -> bool:
    """Is this foreign language assigned to the CI comparison runner?"""
    if sys.platform != "emscripten" or not tag.startswith(IMAGE_PREFIX):
        return False
    import js

    return (
        tag.removeprefix(IMAGE_PREFIX)
        in str(getattr(js, "comparisonImages", "")).split()
    )


def _measure_target(request):
    """Record the external reference tool even when its process fails."""
    import js
    from pyjs import run_sync

    from tests._comparison import record_comparison

    record_comparison(request["image"])
    raw = run_sync(js.measureTarget(json.dumps(request)))
    return raw


def _comparison(image, script, scratch, extension, timeout):
    """Send only the emitted target and probe files to the comparison runtime."""
    import base64

    request = {
        "image": image.removeprefix(IMAGE_PREFIX),
        "script": script.name,
        "extension": extension,
        "timeout": timeout,
        "files": {
            str(path.relative_to(scratch)): base64.b64encode(path.read_bytes()).decode()
            for path in scratch.rglob("*")
            if path.is_file()
        },
    }
    raw = _measure_target(request)
    result = json.loads(raw)
    if isinstance(result, dict) and result.get("probe_exit") == 1:
        raise RuntimeError(
            f"probe container {image!r} exited 1\n"
            f"stdout: {result['stdout']}\nstderr: {result['stderr']}"
        )
    (scratch / "result.json").write_text(raw)
    return result


def probe_available(tag: str) -> bool:
    """Require each target in the browser just as in a named-image CI run."""
    if sys.platform == "emscripten":
        if browser_probe(tag) is None and not _external(tag):
            raise RuntimeError(f"no comparison tool installed for {tag}")
        return True
    return image_available(tag)


def require_probe(image: str) -> None:
    """Require the selected reference tool on the host that runs it."""
    if sys.platform != "emscripten" and not docker_available():
        raise RuntimeError(
            "docker daemon not reachable; the session-scope "
            "`_ensure_docker_environment` autouse fixture should have "
            "started it"
        )
    if not probe_available(image):
        raise RuntimeError(
            f"docker image {image!r} not available; the session-scope "
            f"`_ensure_docker_environment` autouse fixture should have "
            f"built it"
        )


def _browser_pyro(scratch: pathlib.Path) -> None:
    """Score conditioned traces without booting LibTorch for every point set."""
    import pyro
    import torch

    from tests.transpile.probes._scripts import pyro as driver

    # The driver creates a fresh namespace for each emitted model. Pyro
    # provides scopes for its process-wide state, including all three RNGs.
    state = pyro.util.get_rng_state()
    dtype = torch.get_default_dtype()
    validate = torch.distributions.Distribution._validate_args
    try:
        torch.set_default_dtype(torch.float32)
        with (
            pyro.get_param_store().scope(),
            pyro.validation_enabled(),
            torch.enable_grad(),
        ):
            driver.main(scratch)
    except Exception as error:
        raise RuntimeError(f"Pyro probe failed: {error}") from error
    finally:
        pyro.util.set_rng_state(state)
        torch.set_default_dtype(dtype)
        torch.distributions.Distribution.set_default_validate_args(validate)


def _browser_result(scratch: pathlib.Path, entry: str, timeout: float) -> dict | list:
    """Mount the probe inputs under /io in an isolated CPython interpreter."""
    from tests._fresh_python import fresh_python

    bootstrap = f"""
import os, runpy, sys
os.symlink(os.getcwd(), "/io")
sys.path[:0] = ["/io", "/repo"]
runpy.run_path({("/io/" + entry)!r}, run_name="__main__")
"""
    proc = fresh_python(
        bootstrap,
        cwd=scratch.resolve(),
        inputs=(scratch,),
        outputs=("result.json",),
        timeout=timeout,
    )
    result = scratch / "result.json"
    if proc.returncode or not result.is_file():
        raise RuntimeError(f"{entry} browser probe failed: {proc.stderr}")
    return json.loads(result.read_bytes())


def image_available(tag: str) -> bool:
    """True iff a Docker image is present, in a run that may lack it.

    A run that names its images has every one of them, so a test that asks
    for another, or finds one absent, is an error of the run's declaration.
    Answering False there would let a test compare fewer targets and pass.

    Parameters
    ----------
    tag : str
        The image tag.

    Returns
    -------
    bool
        Whether the image is present.

    Raises
    ------
    RuntimeError
        If the run names its images and the image is not among them, or is
        absent.
    """
    named = named_image_tags()
    present = image_present(tag)
    if named is not None and (tag not in named or not present):
        raise RuntimeError(
            f"a test needs the image {tag}, which is "
            + ("absent" if tag in named else f"not among `{PROBE_IMAGES_ENV}`")
        )
    return present


def image_present(tag: str) -> bool:
    """True iff a Docker image matching ``tag`` is built or pulled locally.

    Uses ``docker images --filter reference=<tag>`` rather than
    ``docker image inspect`` because Docker Desktop 28+ has a daemon
    bug where ``image inspect <name>`` and ``image inspect
    <name>:latest`` both raise ``No such image`` even when ``docker
    images`` lists the image. The filter-form query goes through a
    different daemon path and reliably returns the image when it
    exists.

    Parameters
    ----------
    tag : str
        The image tag.

    Returns
    -------
    bool
        Whether the image is present; once seen, True for the rest of
        the process.
    """
    if tag in _IMAGES_SEEN:
        return True
    if not docker_available():
        return False
    try:
        completed = subprocess.run(
            [
                "docker",
                "images",
                "--filter",
                f"reference={tag}",
                "--format",
                "{{.ID}}",
            ],
            capture_output=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired, OSError:
        return False
    if completed.returncode != 0:
        return False
    present = bool(completed.stdout.strip())
    if present:
        _IMAGES_SEEN.add(tag)
    return present


#: Environment variable naming the directory that holds memoised probe
#: results. Unset, nothing is cached and every call runs its container.
PROBE_CACHE_ENV = "QUIVERS_PROBE_CACHE"

#: Environment variable that, set to ``1``, keeps the cache write-only:
#: every call runs its container and stores what it measured, and no
#: stored measurement answers a call. A run that certifies a commit sets
#: it, so that its own measurements are fresh and later runs may use them.
PROBE_CACHE_RECORD_ENV = "QUIVERS_PROBE_CACHE_RECORD"


def probe_cache_dir() -> pathlib.Path | None:
    """The probe cache directory, or None when caching is off.

    Caching is opt-in rather than the default. A memoised measurement
    is only as trustworthy as the key that selects it, and a suite that
    gates a release should be able to run every container for real; the
    variable is set on the tiers where turnaround matters and left
    unset where it does not.
    """
    configured = os.environ.get(PROBE_CACHE_ENV)
    if not configured:
        return None
    path = pathlib.Path(configured).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def image_id(tag: str) -> str | None:
    """The local image ID for `tag`, or None when it cannot be read.

    The cache keys on this rather than on the tag. A tag is a mutable
    pointer: rebuilding `panproto-test-julia` with a changed Dockerfile
    leaves the name identical and every cached measurement taken under
    the old image wrong.
    """
    completed = subprocess.run(
        ["docker", "images", "--filter", f"reference={tag}", "--format", "{{.ID}}"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if completed.returncode != 0:
        return None
    ids = completed.stdout.split()
    return ids[0] if ids else None


def _probe_cache_key(
    *,
    image: str,
    resolved_image_id: str,
    source: bytes,
    source_ext: str,
    points: list[dict],
    shapes: dict[str, list[int]] | None,
    dtypes: dict[str, str] | None,
    script: pathlib.Path,
    side_files: Mapping[str, bytes],
) -> str:
    """Digest every input that can move the measurement.

    That is the image the code runs under, the emitted source and its
    extension, the points, the shape and dtype side-tables, the probe
    script together with the reshape helpers copied in beside it, and
    every other file the caller placed in the mounted directory. A
    probe reads its instructions from that directory, so a file there
    that the key ignored (the list of names to export, for one) would
    let a measurement taken without it answer a call made with it.
    Anything omitted here is something that can change while the cache
    keeps answering with a stale number, so files are hashed by content
    as well as by name.

    Parameters
    ----------
    image : str
        The image tag.
    resolved_image_id : str
        The image identifier the tag resolves to.
    source : bytes
        The emitted program.
    source_ext : str
        The program's file extension.
    points : list[dict]
        The points the probe scores.
    shapes : dict[str, list[int]] | None
        The shape side-table.
    dtypes : dict[str, str] | None
        The dtype side-table.
    script : pathlib.Path
        The probe script.
    side_files : Mapping[str, bytes]
        The other files in the mounted directory, by relative path.

    Returns
    -------
    str
        The hexadecimal digest.
    """
    digest = hashlib.sha256()
    parts: list[bytes] = [
        image.encode(),
        resolved_image_id.encode(),
        source,
        source_ext.encode(),
        json.dumps(points, sort_keys=True).encode(),
        json.dumps(shapes, sort_keys=True).encode(),
        json.dumps(dtypes, sort_keys=True).encode(),
        script.name.encode(),
        script.read_bytes(),
    ]
    for reshape_name in ("_reshape.py", "_reshape.jl"):
        reshape_path = script.parent / reshape_name
        parts.append(reshape_name.encode())
        parts.append(reshape_path.read_bytes() if reshape_path.exists() else b"")
    for name in sorted(side_files):
        parts.append(name.encode())
        parts.append(side_files[name])
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.hexdigest()


def spelled_keys[ValueT](
    table: dict[str, ValueT], *, target: str | None = None
) -> dict[str, ValueT]:
    """A name-keyed table under the targets' spelling of each name.

    Parameters
    ----------
    table : dict[str, ValueT]
        The table, keyed by names as the reference machine labels them.
    target : str or None, optional
        The rendering target. None uses the common spelling.

    Returns
    -------
    dict[str, ValueT]
        The same table keyed by
        [`target_name`][quivers.transpile.plan.target_name] of each
        name, so a site a program draw renamed (``theta$z``) reaches
        the emitted program under the identifier it declares.
    """
    return {target_name(name, target=target): value for name, value in table.items()}


def spelled_points(points: list[dict], *, target: str | None = None) -> list[dict]:
    """Points with their parameter and data names spelled for the targets.

    Parameters
    ----------
    points : list[dict]
        The points, each a ``params`` and a ``data`` table.
    target : str or None, optional
        The rendering target. None uses the common spelling.

    Returns
    -------
    list[dict]
        The points with every name under the targets' spelling.
    """
    return [
        {
            key: spelled_keys(value, target=target)
            if key in ("params", "data")
            else value
            for key, value in point.items()
        }
        for point in points
    ]


def _side_files(scratch: pathlib.Path, source_ext: str) -> dict[str, bytes]:
    """The files in a probe's mounted directory that the caller put there.

    Parameters
    ----------
    scratch : pathlib.Path
        The directory mounted into the container.
    source_ext : str
        The extension of the emitted program, which names the source
        file `run_probe` writes.

    Returns
    -------
    dict[str, bytes]
        Each file's content by its path relative to `scratch`, leaving
        out the files `run_probe` writes from its own arguments and the
        result the probe writes back.
    """
    own = {
        f"source.{source_ext}",
        "points.json",
        "shapes.json",
        "dtypes.json",
        "probe.py",
        "_reshape.py",
        "_reshape.jl",
        "result.json",
    }
    return {
        path.relative_to(scratch).as_posix(): path.read_bytes()
        for path in sorted(scratch.rglob("*"))
        if path.is_file() and path.relative_to(scratch).as_posix() not in own
    }


def run_probe(
    *,
    image: str,
    script: pathlib.Path,
    source: bytes,
    source_ext: str,
    points: list[dict],
    scratch: pathlib.Path,
    timeout: float = 120.0,
    shapes: dict[str, list[int]] | None = None,
    dtypes: dict[str, str] | None = None,
) -> dict:
    """Invoke a probe image against ``source`` + ``points``.

    Layout under the bind-mounted ``scratch`` directory:

    ```
    /io/source.<ext>   # transpiled source bytes
    /io/points.json    # list[Point.dict()]
    /io/shapes.json    # {name -> [dim, ...]} (omitted when shapes is None)
    /io/dtypes.json    # {name -> "int" | "float"} (omitted when dtypes is None)
    /io/probe.py       # the entrypoint script for this backend
    /io/_reshape.py    # the shared reshape helper (Python probes import it)
    /io/_reshape.jl    # the shared reshape helper (Julia probes include it)
    /io/result.json    # probe writes this
    ```

    Probes that need to reshape flat-list `Point` values back into
    multi-dim arrays read `shapes.json` (and optionally `dtypes.json`).
    When the caller omits either file, the probe falls through to its
    legacy scalar / list contract.

    The container is launched read-only against /io except for the
    result file; this lets the host harness reason about side effects.

    Returns the decoded JSON object the script wrote to result.json.
    """
    scratch.mkdir(parents=True, exist_ok=True)
    source_path = scratch / f"source.{source_ext}"
    source_path.write_bytes(source)
    target = "stan" if source_ext == "stan" else None
    (scratch / "points.json").write_text(
        json.dumps(spelled_points(points, target=target))
    )
    if shapes is not None:
        (scratch / "shapes.json").write_text(
            json.dumps(spelled_keys(shapes, target=target))
        )
    if dtypes is not None:
        (scratch / "dtypes.json").write_text(
            json.dumps(spelled_keys(dtypes, target=target))
        )
    (scratch / "probe.py").write_bytes(script.read_bytes())
    # The per-backend probe scripts import a shared reshape helper that
    # sits beside them in `_scripts/`: Python probes do `from _reshape
    # import ...` and Julia probes `include("/io/_reshape.jl")`. Copy
    # both reshape modules from the script's own directory into `/io/`
    # so the container-side import resolves whatever the probe language.
    for reshape_name in ("_reshape.py", "_reshape.jl"):
        reshape_path = script.parent / reshape_name
        if reshape_path.exists():
            (scratch / reshape_name).write_bytes(reshape_path.read_bytes())
    result_path = scratch / "result.json"
    if result_path.exists():
        result_path.unlink()

    browser_script = browser_probe(image)
    if browser_script is not None:
        if script.name != browser_script:
            raise RuntimeError(f"expected {browser_script}, got {script.name}")
        if browser_script == "pyro.py":
            _browser_pyro(scratch)
            return json.loads(result_path.read_bytes())
        if browser_script == "webppl.py":
            # WebPPL itself already runs in a disposable JS worker. Reuse
            # the Python driver without loading a second copy of LibTorch.
            from tests.transpile.probes._scripts import webppl

            try:
                webppl.main(scratch)
            except ValueError as error:
                # The standalone driver reports an invalid export as a
                # failed probe. Preserve the diagnostic in either host.
                raise RuntimeError(f"WebPPL probe failed: {error}") from error
            return json.loads(result_path.read_bytes())
        return _browser_result(scratch, "probe.py", timeout)

    # Each per-backend image carries `ENTRYPOINT ["python"]` (Python
    # backends) or its target-language equivalent (`julia`, `node`,
    # `jags`); the container takes the script path as the single
    # post-entrypoint argument. Do NOT also pass `python` here -- the
    # entrypoint already provides it, so prefixing would run
    # `python python /io/probe.py` and the container fails with
    # "no such file: /io/python".
    if _external(image):
        return _comparison(image, script, scratch, source_ext, timeout)
    argv = probe_command(image, scratch, "probe.py", source_ext)
    cache_dir = probe_cache_dir()
    cache_path: pathlib.Path | None = None
    if cache_dir is not None:
        resolved = image_id(image)
        if resolved is not None:
            cache_path = cache_dir / (
                _probe_cache_key(
                    image=image,
                    resolved_image_id=resolved,
                    source=source,
                    source_ext=source_ext,
                    points=points,
                    shapes=shapes,
                    dtypes=dtypes,
                    script=script,
                    side_files=_side_files(scratch, source_ext),
                )
                + ".json"
            )
            recording = os.environ.get(PROBE_CACHE_RECORD_ENV) == "1"
            if not recording and cache_path.exists():
                # The inputs above are already on disk, so a caller that
                # inspects the scratch sees what this call wrote either
                # way. What the hit skips is the container, and the key
                # says the container ran on exactly these bytes under
                # exactly this image.
                cached = json.loads(cache_path.read_text())
                result_path.write_text(json.dumps(cached))
                return cached

    completed = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "DOCKER_BUILDKIT": "1"},
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"probe container {image!r} exited {completed.returncode}\n"
            f"stdout: {completed.stdout}\n"
            f"stderr: {completed.stderr}"
        )
    if not result_path.exists():
        raise RuntimeError(
            f"probe container {image!r} did not write /io/result.json\n"
            f"stdout: {completed.stdout}\n"
            f"stderr: {completed.stderr}"
        )
    result = json.loads(result_path.read_text())
    if cache_path is not None:
        # Write through a unique temporary name and rename, so two
        # xdist workers finishing the same cell cannot leave a reader
        # holding half a file.
        staged = cache_path.with_suffix(f".{os.getpid()}.tmp")
        staged.write_text(json.dumps(result))
        staged.replace(cache_path)
    return result


__all__ = [
    "PROBE_CACHE_ENV",
    "PROBE_CACHE_RECORD_ENV",
    "PROBE_IMAGES_ENV",
    "docker_available",
    "image_available",
    "browser_probe",
    "probe_available",
    "require_probe",
    "image_id",
    "image_present",
    "named_image_tags",
    "probe_cache_dir",
    "run_probe",
]


def run_probe_script(
    *,
    image: str,
    script: pathlib.Path,
    scratch: pathlib.Path,
    timeout: float = 900.0,
) -> dict | list:
    """Run one probe script against whatever the caller placed in ``scratch``.

    The script is copied to ``/io/<name>`` beside the caller's inputs and
    launched through the image's entrypoint; it writes ``/io/result.json``.

    Parameters
    ----------
    image : str
        The probe image tag.
    script : pathlib.Path
        The probe script; its language must match the image's entrypoint.
    scratch : pathlib.Path
        The bind-mounted directory holding the script's inputs.
    timeout : float
        Seconds before the container is killed.

    Returns
    -------
    dict | list
        The decoded ``result.json``.

    Raises
    ------
    AssertionError
        If the container exits nonzero, with the tail of its stderr.
    """
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / script.name).write_bytes(script.read_bytes())
    result_path = scratch / "result.json"
    if result_path.exists():
        result_path.unlink()
    if browser_probe(image) is not None and script.suffix == ".py":
        return _browser_result(scratch, script.name, timeout)
    if _external(image):
        return _comparison(image, script, scratch, None, timeout)
    completed = subprocess.run(
        probe_command(image, scratch, script.name),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    return json.loads(result_path.read_text())
