"""Arcs whose weight is the semiring's zero are not part of a draw's lattice.

A Markov relation's weights are probabilities, so an arc of weight 0.0 is
the semiring's zero: no path of positive weight takes it. A channel with
such arcs (``dense``) and the same channel without them (``sparse``)
define the same weighted relation, composed between an edit machine and
its inverse. Since the zero arcs are left out of the lattice that a draw
and a path entropy build, drawing from the two is the same draw, their
path entropies are equal, and each query needs the same closure.
"""

from __future__ import annotations

from functools import cache

import pytest
import torch

from quivers.core.relations.switches import CompileOptions, engine_options
from quivers.dsl import loads
from quivers.qiec.entries import invoke_entry
from quivers.qiec.evaluator import RuntimeRecord
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.module import QiecModule

_SYMBOLS = range(3)


def _channel(name: str, dense: bool) -> list[str]:
    """Declare a one-state channel that keeps each symbol.

    Parameters
    ----------
    name : str
        The relation's name.
    dense : bool
        Whether it also has an arc of weight ``moved`` from each symbol to
        every other.

    Returns
    -------
    list[str]
        The declaration's lines.
    """
    lines = [
        f"relation {name} [algebra=markov, states=1]",
        "    input Sym",
        "    output Sym",
        "    initial 0 [weight=one]",
    ]
    for x in _SYMBOLS:
        lines.append(f"    arc 0 -> 0 [labels=({x}, {x}), weight=kept]")
        if dense:
            lines.extend(
                f"    arc 0 -> 0 [labels=({x}, {y}), weight=moved]"
                for y in _SYMBOLS
                if y != x
            )
    lines.append("    final 0 [weight=one]")
    return lines


def _source() -> str:
    """The module: an edit machine, both channels, and their entries.

    Returns
    -------
    str
        The QVR source.
    """
    edit = [
        "relation edit [algebra=markov, states=1]",
        "    input Sym",
        "    output Sym",
        "    initial 0 [weight=one]",
    ]
    for x in _SYMBOLS:
        edit.append(f"    arc 0 -> 0 [labels=({x}, {x}), weight=copy]")
        edit.append(f"    arc 0 -> 0 [labels=({x}, eps), weight=delete]")
        edit.append(f"    arc 0 -> 0 [labels=(eps, {x}), weight=insert]")
        edit.extend(
            f"    arc 0 -> 0 [labels=({x}, {y}), weight=substitute]"
            for y in _SYMBOLS
            if y != x
        )
    edit.append("    final 0 [weight=stop]")
    weights = (
        "{one = 1.0, copy = 0.7, delete = 0.05, insert = 0.05, "
        "substitute = 0.01, stop = 0.1, kept = 1.0, moved = 0.0}"
    )
    entries: list[str] = []
    for name in ("via_sparse", "via_dense"):
        entries += [
            f"export define draw_{name}(closure : Int) : Text !{{random}} =",
            f"    let w = {weights}",
            "    let lim = {states = 200000, work = 4000000, closure = closure}",
            f'    let path <- {name}.sample({name}.tape0("abcab"), {name}.any1, w, lim)',
            f"    let word <- {name}.text1(path.tape1)",
            "    return {word = word, weight = path.weight}",
            "",
            f"export define mass_{name}() : Real !{{}} =",
            f"    let w = {weights}",
            "    let lim = {states = 200000, work = 4000000, closure = 4096}",
            f'    {name}.weight({name}.tape0("abcab"), {name}.any1, w, lim)',
            "",
            f"export define entropy_{name}(closure : Int) : Real !{{}} =",
            f"    let w = {weights}",
            "    let lim = {states = 200000, work = 4000000, closure = closure}",
            f'    {name}.entropy({name}.tape0("abcab"), {name}.any1, w, lim)',
            "",
        ]
    return "\n".join(
        [
            "import std.strings as S",
            "",
            "record Text {word : String, weight : Real}",
            "object Sym : {a, b, c}",
            "",
            *edit,
            "",
            *_channel("sparse", False),
            "",
            *_channel("dense", True),
            "",
            "relation via_sparse = compose(compose(edit, sparse), invert(edit))",
            "relation via_dense = compose(compose(edit, dense), invert(edit))",
            "",
            *entries,
        ]
    )


@cache
def _module() -> QiecModule:
    """The compiled module, built once.

    Returns
    -------
    QiecModule
        The module's QIEC.
    """
    return loads(_source()).qiec


def _draw(name: str, closure: int, seed: int) -> tuple[str, float]:
    """Draw one path of a composed relation.

    Parameters
    ----------
    name : str
        The relation, ``via_sparse`` or ``via_dense``.
    closure : int
        The closure limit.
    seed : int
        The run's seed.

    Returns
    -------
    tuple[str, float]
        The drawn output word and the path's weight.
    """
    value = invoke_entry(_module(), f"draw_{name}", (closure,), seed=seed).value
    assert isinstance(value, RuntimeRecord)
    word, weight = (
        value.values[value.labels.index(label)] for label in ("word", "weight")
    )
    assert isinstance(word, str)
    assert isinstance(weight, torch.Tensor)
    return word, weight.item()


def _entropy(name: str, closure: int, engine: bool) -> float:
    """The entropy of a composed relation's paths.

    Parameters
    ----------
    name : str
        The relation, ``via_sparse`` or ``via_dense``.
    closure : int
        The closure limit.
    engine : bool
        Whether the engine serves the query, rather than the path walks.

    Returns
    -------
    float
        The entropy.
    """
    with engine_options(enabled=engine):
        value = invoke_entry(_module(), f"entropy_{name}", (closure,)).value
    assert isinstance(value, torch.Tensor)
    return value.item()


# each query, and the evaluator that serves it: the engine's lattice, or
# the observation graph's path walks
_QUERIES = ("draw", "entropy by the engine", "entropy by the path walks")


def _refused(query: str, name: str, closure: int) -> bool:
    """Whether a query is refused for exceeding its closure limit.

    Parameters
    ----------
    query : str
        One of `_QUERIES`.
    name : str
        The relation, ``via_sparse`` or ``via_dense``.
    closure : int
        The closure limit.

    Returns
    -------
    bool
        True when the query is refused for its closure.
    """
    try:
        if query == "draw":
            _draw(name, closure, 0)
        else:
            _entropy(name, closure, query == "entropy by the engine")
    except ExecutionFailure as failure:
        assert "closure" in str(failure)
        return True
    return False


@cache
def _smallest_closure(query: str) -> int:
    """The smallest closure limit a query of the sparse relation runs with.

    Parameters
    ----------
    query : str
        One of `_QUERIES`.

    Returns
    -------
    int
        The limit, found by doubling and then bisection.
    """
    closure = 1
    while _refused(query, "via_sparse", closure):
        closure *= 2
    low = closure // 2
    while low + 1 < closure:
        middle = (low + closure) // 2
        if _refused(query, "via_sparse", middle):
            low = middle
        else:
            closure = middle
    return closure


def test_both_channels_define_the_same_relation() -> None:
    """The two channels give the same total weight."""
    sparse = invoke_entry(_module(), "mass_via_sparse", ()).value
    dense = invoke_entry(_module(), "mass_via_dense", ()).value
    assert isinstance(sparse, torch.Tensor) and isinstance(dense, torch.Tensor)
    assert dense.item() == sparse.item()


@pytest.mark.parametrize("seed", (0, 3, 11))
def test_a_channel_with_zero_arcs_draws_what_one_without_them_draws(seed: int) -> None:
    """A seeded draw is the same word and weight from either channel.

    Parameters
    ----------
    seed : int
        The run's seed.
    """
    closure = _smallest_closure("draw")
    assert _draw("via_dense", closure, seed) == _draw("via_sparse", closure, seed)


@pytest.mark.parametrize("seed", (0, 3, 11))
def test_a_materialized_channel_with_zero_arcs_draws_what_one_without_them_draws(
    seed: int,
) -> None:
    """Without the lazy plan, a seeded draw is the same from either channel.

    The composed relation is then materialized before it is observed, and
    the draw is taken from that machine without its zero-weight arcs.

    Parameters
    ----------
    seed : int
        The run's seed.
    """
    with engine_options(compile=CompileOptions(lazy=False)):
        # the materialized machine has its own components, so its least
        # closure is found on the sparse channel, and the dense one runs at
        # it too
        closure = 1
        while _refused("draw", "via_sparse", closure):
            closure *= 2
        dense = _draw("via_dense", closure, seed)
        sparse = _draw("via_sparse", closure, seed)
    assert dense == sparse


@pytest.mark.parametrize("engine", (True, False))
def test_a_channel_with_zero_arcs_has_the_entropy_of_one_without_them(
    engine: bool,
) -> None:
    """The two channels' path entropies are equal.

    Parameters
    ----------
    engine : bool
        Whether the engine serves the query, rather than the path walks.
    """
    closure = _smallest_closure(_QUERIES[1 if engine else 2])
    dense = _entropy("via_dense", closure, engine)
    sparse = _entropy("via_sparse", closure, engine)
    if engine:
        # the engine's plan keeps the zero arcs, whose terms are exact
        # zeros, but its sums may then run in another order, as under the
        # ArcWeight backend
        assert dense == pytest.approx(sparse, rel=1e-12, abs=0.0)
    else:
        # the path walks drop them, so both build the same lattice
        assert dense == sparse


@pytest.mark.parametrize("query", _QUERIES)
def test_zero_arcs_do_not_enlarge_the_closure_a_query_needs(query: str) -> None:
    """The dense channel needs the same smallest closure as the sparse one.

    Parameters
    ----------
    query : str
        One of `_QUERIES`.
    """
    closure = _smallest_closure(query)
    assert closure > 1
    assert not _refused(query, "via_dense", closure)
    assert _refused(query, "via_dense", closure - 1)
