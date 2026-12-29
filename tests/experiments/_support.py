"""Shared fixtures of the experiment tests: small projects written to disk."""

from __future__ import annotations

from pathlib import Path

from quivers.experiments import file_digest, render_pin
from quivers.incremental.store import ArtifactStore
from quivers.qiec.serialization import JsonValue

DATA = "[0.1, 0.2, 0.3, 0.4]\n"

PROGRAM = """object Obs : FinSet 4

export program regression(scale : Real) : Obs -> Real 1
    let a <- sample Normal(loc=0.0, scale=scale)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

export define triple(n : Int) : Int !{{}} =
    return n * 3

experiment forward
    program regression
    data y <- "y.json" {pin}
    infer sample
    seed 3
    sweep scale in [0.5, 1.0, 2.0]

experiment tripled
    program triple
    fix n = 4
    infer sample
    seed 1
"""

HANDLERS = """effect World
    holds : Int -> Bool

instance world : World

handler parity for World : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    holds(n : Int) resumes 1 =>
        let half = n / 2
        resume(2 * half == n)

handler always for World : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    holds(n : Int) resumes 1 =>
        resume(true)

define score(n : Int) : Real !{{world}} =
    let b <- perform world.holds(n)
    if b then
        return 1.0
    else
        return 0.25

define handled(n : Int) : Real !{{}} =
    handle world with parity in
        score(n)

experiment parity_run
    program score
    fix n = {n}
    infer sample
    seed 0
    handle world with {handler}
"""

SIGNATURES = """export signature WorldModel
    define weight(n : Int) : Real !{}

hole Worlds : WorldModel
"""

DISCOURSE = """import sigs
import Worlds

export define score(n : Int) : Real !{} =
    let w <- Worlds.weight(n)
    return w * 2.0
"""

BOOLEAN = """export define weight(n : Int) : Real !{} =
    return 1.0
"""

GRADED = """export define weight(n : Int) : Real !{} =
    let x = n * 1.0
    return x / 10.0
"""

LINKED = """import discourse

experiment linked
    program discourse.score
    fix n = 3
    infer sample
    seed 1
{link}"""


def store_of(root: Path) -> ArtifactStore:
    """The artifact store of a test project.

    Parameters
    ----------
    root : Path
        The project directory.

    Returns
    -------
    ArtifactStore
        The store under ``.qvr/cache``.
    """
    return ArtifactStore(root / ".qvr" / "cache")


def pin_of(path: Path) -> str:
    """The pin of a file's current content.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    str
        ``@blake3:<digest>``.
    """
    return render_pin(file_digest(path.read_bytes()))


def write_program(root: Path, *, data: str = DATA) -> Path:
    """Write the regression project with its data pinned.

    Parameters
    ----------
    root : Path
        The project directory.
    data : str
        The data file's content.

    Returns
    -------
    Path
        The module file.
    """
    (root / ".qvr").mkdir(parents=True, exist_ok=True)
    (root / "y.json").write_text(data)
    module = root / "model.qvr"
    module.write_text(PROGRAM.format(pin=pin_of(root / "y.json")))
    return module


def write_handlers(root: Path, *, n: int = 4, handler: str = "parity") -> Path:
    """Write the handler-installing project.

    Parameters
    ----------
    root : Path
        The project directory.
    n : int
        The fixed argument.
    handler : str
        The handler the experiment installs.

    Returns
    -------
    Path
        The module file.
    """
    (root / ".qvr").mkdir(parents=True, exist_ok=True)
    module = root / "worlds.qvr"
    module.write_text(HANDLERS.format(n=n, handler=handler))
    return module


def write_linked(root: Path, link: str) -> Path:
    """Write the package with a hole and an experiment that links it.

    Parameters
    ----------
    root : Path
        The project directory.
    link : str
        The experiment's link clause line (empty for none).

    Returns
    -------
    Path
        The experiment's module file.
    """
    (root / ".qvr").mkdir(parents=True, exist_ok=True)
    (root / "worlds").mkdir(exist_ok=True)
    (root / "sigs.qvr").write_text(SIGNATURES)
    (root / "discourse.qvr").write_text(DISCOURSE)
    (root / "worlds" / "boolean.qvr").write_text(BOOLEAN)
    (root / "worlds" / "graded.qvr").write_text(GRADED)
    module = root / "main.qvr"
    module.write_text(LINKED.format(link=f"    {link}\n" if link else ""))
    return module


def at(value: JsonValue, *path: str | int) -> JsonValue:
    """Follow a path of keys and indices into a JSON value.

    Parameters
    ----------
    value : JsonValue
        A record or document.
    *path : str | int
        Object keys and list indices, outermost first.

    Returns
    -------
    JsonValue
        The value at the path.

    Raises
    ------
    AssertionError
        If a step meets a value of another shape.
    """
    for key in path:
        if isinstance(key, str):
            assert isinstance(value, dict), f"{key!r} of a non-object"
            value = value[key]
        else:
            assert isinstance(value, list), f"[{key}] of a non-list"
            value = value[key]
    return value


def obj(value: JsonValue, *path: str | int) -> dict[str, JsonValue]:
    """The JSON object at a path.

    Parameters
    ----------
    value : JsonValue
        A record or document.
    *path : str | int
        The path.

    Returns
    -------
    dict[str, JsonValue]
        The object.

    Raises
    ------
    AssertionError
        If the value there is not an object.
    """
    found = at(value, *path)
    assert isinstance(found, dict)
    return found


def items(value: JsonValue, *path: str | int) -> list[JsonValue]:
    """The JSON list at a path.

    Parameters
    ----------
    value : JsonValue
        A record or document.
    *path : str | int
        The path.

    Returns
    -------
    list[JsonValue]
        The list.

    Raises
    ------
    AssertionError
        If the value there is not a list.
    """
    found = at(value, *path)
    assert isinstance(found, list)
    return found
