"""Memory of relation queries in a fit does not grow with the number of calls, steps, or draws.

A fit scores every observation before one backward pass, so whatever a
query call leaves in the autograd graph is held once per call. The
channel here is `compose(compose(perceive, spell), prefer)`, the shape of
a noisy-channel fit.
The tests require that a `log_prob` call leaves a constant number of
autograd nodes, that repeated calls on the same words reuse their
compiled plans, and that a fit's peak resident memory does not grow with
its number of steps.
"""

from __future__ import annotations

import subprocess
import sys
from functools import cache
from pathlib import Path

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec.entries import invoke_entry

_SOURCE = """import std.strings as S

object Phones : {a, b}
object Letters : {a, b}

relation perceive [algebra=markov, states=1]
    input Phones
    output Phones
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=copy]
    arc 0 -> 0 [labels=(1, 1), weight=copy]
    arc 0 -> 0 [labels=(0, 1), weight=substitute]
    arc 0 -> 0 [labels=(1, 0), weight=substitute]
    arc 0 -> 0 [labels=(0, eps), weight=delete]
    arc 0 -> 0 [labels=(1, eps), weight=delete]
    arc 0 -> 0 [labels=(eps, 0), weight=insert]
    arc 0 -> 0 [labels=(eps, 1), weight=insert]
    final 0 [weight=stop]

relation spell [algebra=markov, states=1]
    input Phones
    output Letters
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=one]
    arc 0 -> 0 [labels=(1, 1), weight=one]
    final 0 [weight=one]

relation prefer [algebra=markov, states=3]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=token_a]
    arc 0 -> 0 [labels=(1, 1), weight=token_b]
    arc 0 -> 1 [labels=(0, 0), weight=token_ab]
    arc 1 -> 0 [labels=(1, 1), weight=one]
    arc 0 -> 2 [labels=(1, 1), weight=token_ba]
    arc 2 -> 0 [labels=(0, 0), weight=one]
    final 0 [weight=token_end]

relation heard = compose(perceive, spell)
relation channel = compose(heard, prefer)

define weights(iota : Real, del : Real, sub : Real) : {one : Real, copy : Real, substitute : Real, delete : Real, insert : Real, stop : Real, token_a : Real, token_b : Real, token_ab : Real, token_ba : Real, token_end : Real} !{} =
    let keep = 1.0 - iota
    return {one = 1.0, copy = keep * (1.0 - del - sub), substitute = keep * sub, delete = keep * del, insert = 0.5 * iota, stop = keep, token_a = 0.2, token_b = 0.2, token_ab = 0.25, token_ba = 0.25, token_end = 0.1}

export define adjusted(m : String, h : String, iota : Real, del : Real, sub : Real) : LogWeight !{} =
    let w <- weights(iota, del, sub)
    channel.log_prob(channel.tape0(m), channel.tape1(h), w, {states = 20000, work = 400000, closure = 256})

define observed() : String[Fin 6, Fin 2] !{} =
    return [["abba", "abba"], ["aab", "ab"], ["babb", "bab"], ["aaba", "aaab"], ["bba", "bbaa"], ["abab", "abb"]]

define pair_score(pair : String[Fin 2], iota : Real, del : Real, sub : Real) : LogWeight !{} =
    let w <- weights(iota, del, sub)
    channel.log_prob(channel.tape0(pair[0]), channel.tape1(pair[1]), w, {states = 20000, work = 400000, closure = 256})

object Item : FinSet 1
object Out : Real 1

export program fit_channel : Item -> Out
    let edits <- sample Dirichlet(concentration=[1.0, 1.0, 1.0])
    let iota <- sample Beta(concentration1=1.0, concentration0=1.0)
    let pairs <- observed()
    let scores <- traverse(pairs, pair -> pair_score(pair, iota, edits[0], edits[1]))
    let ll = sum(map(scores, s -> weight_value(s)))
    score likelihood = ll
    return ll

experiment fit
    program fit_channel
    infer svi(steps = STEPS, learning_rate = 0.05, draws = DRAWS)
    seed 5
"""

_PAIRS = (("abba", "abba"), ("aab", "ab"), ("babb", "bab"), ("aaba", "aaab"))


@cache
def _module():
    source = _SOURCE.replace("STEPS", "2").replace("DRAWS", "2")
    return loads(source).qiec


def _nodes(tensor: torch.Tensor) -> int:
    seen, stack = set(), [tensor.grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        stack.extend(following for following, _ in node.next_functions)
    return len(seen)


def _score(rounds: int) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    weights = tuple(
        torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for value in (0.1, 0.1, 0.15)
    )
    total = torch.zeros((), dtype=torch.float64)
    for _ in range(rounds):
        for m, h in _PAIRS:
            value = invoke_entry(_module(), "adjusted", (m, h, *weights)).value
            total = total + value
    return total, weights


def test_the_graph_left_by_query_calls_grows_by_a_constant_per_call():
    one, _ = _score(1)
    three, weights = _score(3)
    per_call = (_nodes(three) - _nodes(one)) / (2 * len(_PAIRS))
    # the weights record and the ratio of two fused path sums, whatever
    # the plan's size
    assert per_call <= 40, per_call
    assert all(g is not None for g in torch.autograd.grad(three, weights))


def test_repeated_calls_reuse_their_compiled_plans():
    from quivers.qiec._text_relation import _Query

    _score(1)
    before = _plan_count(_Query)
    _score(2)
    assert _plan_count(_Query) == before


def _plan_count(query_class) -> int:
    import gc

    return sum(
        item.recipe_query.cache_info().currsize
        for item in gc.get_objects()
        if isinstance(item, query_class)
    )


def _peak_rss(tmp_path: Path, steps: int, draws: int) -> int:
    """The peak resident memory, in kilobytes, of a process that runs one fit."""
    (tmp_path / ".qvr").mkdir(exist_ok=True)
    path = tmp_path / f"fit{steps}_{draws}.qvr"
    path.write_text(_SOURCE.replace("STEPS", str(steps)).replace("DRAWS", str(draws)))
    if sys.platform == "emscripten":
        import js
        from pyjs import run_sync

        # Linux tracks VmHWM on the renderer process, outside its WASM heap.
        return int(run_sync(js.measurePeak(path.read_text())))
    script = (
        "import resource, sys\n"
        "from quivers.cli import main\n"
        f"code = main(['experiment', 'run', {str(path)!r} + ':fit', '--rerun'])\n"
        "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)\n"
        "sys.exit(code)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=1200,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    peak = int(done.stdout.strip().splitlines()[-1])
    # getrusage reports the peak in kilobytes on Linux and in bytes on macOS
    return peak // 1024 if sys.platform == "darwin" else peak


@pytest.mark.slow
def test_a_fit_does_not_grow_with_its_steps_or_draws(tmp_path):
    small = _peak_rss(tmp_path, 2, 2)
    large = _peak_rss(tmp_path, 12, 40)
    # kilobytes: growth is bounded by a fixed allowance, not proportional
    # to the six times more steps and twenty times more draws
    assert large - small < 64 * 1024, (small, large)
    assert large < 1024 * 1024, large
