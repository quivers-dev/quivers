"""Time the generated relation queries on the reference machine.

Each case runs in a child process with its own timeout, so the harness
always finishes and reports a case that did not as ``timeout``. The cases
follow the targets of the relation engine: a one-state edit transducer
over eight symbols with insertion loops and closure enabled, `log_prob`
with and without gradients at several word lengths, the output mass with
the output tape unobserved, 256 pairs by repeated calls, a transducer
composed with the closure of a 2,000-entry lexicon trie, and compile time.
The lexicon cases come in two forms: a trie whose weights are fields, and
a lexicon read from a table, whose weights are constants, so its leaf is
trimmed, determinized, and minimized once
(`quivers.core.relations.engine.constants`); the table cases report CPU
time beside wall time, with the optimization on and off, and the compile
of a 50,000-entry table.

Usage::

    python tools/benchmark_relation_queries.py
    python tools/benchmark_relation_queries.py --timeout 300 --lengths 20 50 100 1000
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from random import Random
from statistics import median
from time import perf_counter

_SYMBOLS = "abcdefgh"


def _edit_source() -> str:
    lines = [
        "object Sigma : {" + ", ".join(_SYMBOLS) + "}",
        "",
        "relation edit [algebra=logprob, states=1]",
        "    input Sigma",
        "    output Sigma",
        "    initial 0 [weight=one]",
    ]
    for i in range(len(_SYMBOLS)):
        for j in range(len(_SYMBOLS)):
            weight = "copy" if i == j else "sub"
            lines.append(f"    arc 0 -> 0 [labels=({i}, {j}), weight={weight}]")
        lines.append(f"    arc 0 -> 0 [labels=({i}, eps), weight=del]")
        lines.append(f"    arc 0 -> 0 [labels=(eps, {i}), weight=ins]")
    lines.append("    final 0 [weight=stop]")
    return "\n".join(lines) + "\n"


_QUERIES = """
define values(copy : Real, sub : Real, del : Real, ins : Real) : edit.Weights !{} =
    return {one = weight(0.0), copy = weight(copy), sub = weight(sub), del = weight(del), ins = weight(ins), stop = weight(-0.1)}

export define conditional(x : String, y : String, copy : Real, sub : Real, del : Real, ins : Real) : LogWeight !{} =
    let w <- values(copy, sub, del, ins)
    edit.log_prob(edit.tape0(x), edit.tape1(y), w, {states = 100000000, work = 1000000000, closure = 64})

export define mass(x : String, copy : Real, sub : Real, del : Real, ins : Real) : LogWeight !{} =
    let w <- values(copy, sub, del, ins)
    edit.weight(edit.tape0(x), edit.any1, w, {states = 100000000, work = 1000000000, closure = 64})
"""


def _lexicon_source(entries: int, seed: int = 7) -> str:
    random = Random(seed)
    words = set()
    while len(words) < entries:
        words.add("".join(random.choice(_SYMBOLS) for _ in range(random.randint(3, 7))))
    children: dict[tuple[int, str], int] = {}
    finals = set()
    for word in sorted(words):
        state = 0
        for symbol in word:
            key = (state, symbol)
            if key not in children:
                children[key] = len(children) + 1
            state = children[key]
        finals.add(state)
    lines = [
        f"relation lexicon [algebra=logprob, states={len(children) + 1}]",
        "    input Sigma",
        "    output Sigma",
        "    initial 0 [weight=entry]",
    ]
    for (source, symbol), target in children.items():
        index = _SYMBOLS.index(symbol)
        lines.append(
            f"    arc {source} -> {target} [labels=({index}, {index}), weight=spell]"
        )
    lines.extend(f"    final {state} [weight=end]" for state in sorted(finals))
    lines.append("")
    lines.append("relation tokens = closure(lexicon)")
    lines.append("relation channel = compose(edit, tokens)")
    return "\n".join(lines) + "\n"


_LEXICON_QUERY = """
export define normalizer(x : String, copy : Real, sub : Real, del : Real, ins : Real) : LogWeight !{} =
    let w = {one = weight(0.0), copy = weight(copy), sub = weight(sub), del = weight(del), ins = weight(ins), stop = weight(-0.1), entry = weight(-0.5), spell = weight(-0.2), end = weight(-0.3)}
    channel.weight(channel.tape0(x), channel.any1, w, {states = 100000000, work = 1000000000, closure = 1000000})
"""


def _lexicon_table(entries: int, seed: int = 7) -> str:
    """A pronunciation table: each word read as itself, with a log weight."""
    random = Random(seed)
    words = set()
    while len(words) < entries:
        words.add("".join(random.choice(_SYMBOLS) for _ in range(random.randint(3, 7))))
    rows = ["phones\tspelling\tlog_prob"]
    for word in sorted(words):
        rows.append(f"{' '.join(word)}\t{word}\t{-random.uniform(2.0, 12.0):.6f}")
    return "\n".join(rows) + "\n"


def _table_source(path: str) -> str:
    return (
        f'relation lexicon [algebra=logprob] from "{path}"\n'
        "    input Sigma\n"
        "    output Sigma\n"
        "    entries [words=(phones, spelling), weight=log_prob, reading=(split, text)]\n"
        "\n"
        "relation tokens = closure(lexicon)\n"
        "relation channel = compose(edit, tokens)\n"
    )


_TABLE_QUERY = """
export define normalizer(x : String, copy : Real, sub : Real, del : Real, ins : Real) : LogWeight !{} =
    let w = {one = weight(0.0), copy = weight(copy), sub = weight(sub), del = weight(del), ins = weight(ins), stop = weight(-0.1)}
    channel.weight(channel.tape0(x), channel.any1, w, {states = 100000000, work = 1000000000, closure = 1000000})
"""


def _timed(function) -> tuple[float, float]:
    """Wall and CPU milliseconds of one call."""
    from time import process_time

    wall, cpu = perf_counter(), process_time()
    function()
    return 1000 * (perf_counter() - wall), 1000 * (process_time() - cpu)


def _table_case(name: str, length: int) -> dict[str, float]:
    """The table-backed lexicon: queries with the optimization on and off, or its compile."""
    import tempfile
    from pathlib import Path

    import torch

    from quivers.core.relations.engine import current_options, engine_options
    from quivers.dsl import Compiler, parse
    from quivers.qiec._text_relation import _query_for
    from quivers.qiec.entries import invoke_entry
    from quivers.qiec.foreign import TextRelationQuery

    torch.set_num_threads(1)
    entries = 2000 if name == "lexicon_table" else length
    with tempfile.TemporaryDirectory() as folder:
        table = Path(folder) / "lexicon.tsv"
        table.write_text(_lexicon_table(entries), encoding="utf-8")
        source = _edit_source() + _table_source(str(table)) + _TABLE_QUERY
        holder = []
        wall, cpu = _timed(
            lambda: holder.append(
                Compiler(parse(source), module_name="benchmark").qiec_module
            )
        )
    module = holder[0]
    assert module is not None
    row: dict[str, float] = {"compile_ms": wall, "compile_cpu_ms": cpu}
    if name == "lexicon_table_compile":
        handlers = {
            h.foreign.operation: h.foreign
            for h in module.handlers
            if isinstance(h.foreign, TextRelationQuery)
            and h.name.startswith("channel.")
        }
        weight = _query_for(handlers["weight"], "channel")
        authored = []
        row["leaf_ms"], row["leaf_cpu_ms"] = _timed(
            lambda: authored.append(weight.recipe)
        )
        options = current_options()
        optimized = []
        row["optimize_ms"], row["optimize_cpu_ms"] = _timed(
            lambda: optimized.append(weight.recipe_in(options))
        )
        # another member's query: the leaf is encoded again, the optimization cached
        other = _query_for(handlers["log_prob"], "channel")
        row["cached_ms"], row["cached_cpu_ms"] = _timed(
            lambda: other.recipe_in(options)
        )
        row["states_before"] = float(authored[0].leaves[-1].num_states)
        row["arcs_before"] = float(authored[0].leaves[-1].num_arcs)
        row["states_after"] = float(optimized[0].leaves[-1].num_states)
        row["arcs_after"] = float(optimized[0].leaves[-1].num_arcs)
        return row
    word = _word(Random(11), length)
    weights = _weights(True)

    def call() -> None:
        value = invoke_entry(module, "normalizer", (word, *weights)).value
        torch.autograd.grad(value, weights)

    for setting in (True, False):
        tag = "on" if setting else "off"
        with engine_options(constants=setting):
            row[f"{tag}_first_ms"], row[f"{tag}_first_cpu_ms"] = _timed(call)
            row[f"{tag}_second_ms"], row[f"{tag}_second_cpu_ms"] = _timed(call)
    return row


def _per_call(length: int, calls: int) -> dict[str, float]:
    """CPU and wall time per call, in process, after a warm-up call.

    `log_prob` with a gradient on a pair of words of the given length, and
    the output mass with the output tape unobserved, each called `calls`
    times on one checked module.
    """
    import torch

    from quivers.dsl import Compiler, parse
    from quivers.qiec.entries import invoke_entry

    torch.set_num_threads(1)
    random = Random(11)
    module = Compiler(
        parse(_edit_source() + _QUERIES), module_name="per_call"
    ).qiec_module
    assert module is not None
    x = _word(random, length)
    y = _noisy(random, x)
    row: dict[str, float] = {"compile_ms": float("nan")}
    for entry, words in (("conditional", (x, y)), ("mass", (x,))):

        def call() -> None:
            weights = _weights(True)
            value = invoke_entry(module, entry, (*words, *weights)).value
            torch.autograd.grad(value, weights)

        call()
        wall, cpu = _timed(lambda: [call() for _ in range(calls)])
        row[f"{entry}_ms"] = wall / calls
        row[f"{entry}_cpu_ms"] = cpu / calls
    return row


_REPOSITORY = __import__("pathlib").Path(__file__).resolve().parents[1]

_FIT_SOURCE = _REPOSITORY / "tests" / "relation_engine" / "test_memory.py"

_STUDY = _REPOSITORY / "tests" / "qiec" / "golden" / "study_channel" / "chan.qvr"


def _fit_source(steps: int, pairs: int, seed: int = 5) -> str:
    """The noisy-channel fit of the memory test, with `pairs` seeded pairs."""
    import ast

    tree = ast.parse(_FIT_SOURCE.read_text())
    source = next(
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "_SOURCE"
    )
    random = Random(seed)
    rows = []
    for _ in range(pairs):
        m = "".join(random.choice("ab") for _ in range(random.randint(4, 8)))
        h = "".join(
            c if random.random() > 0.15 else random.choice("ab")
            for c in m
            if random.random() > 0.1
        )
        rows.append(f'["{m}", "{h}"]')
    source = source.replace("String[Fin 6, Fin 2]", f"String[Fin {pairs}, Fin 2]")
    start = source.index("    return [[")
    end = source.index("\n", start)
    source = source[:start] + "    return [" + ", ".join(rows) + "]" + source[end:]
    return source.replace("STEPS", str(steps)).replace("DRAWS", "2")


def _fit(steps: int, pairs: int) -> tuple[float, float]:
    """Wall seconds and peak resident megabytes of one fit in a child process."""
    import resource
    import tempfile
    from pathlib import Path

    folder = Path(tempfile.mkdtemp())
    (folder / ".qvr").mkdir()
    path = folder / "fit.qvr"
    path.write_text(_fit_source(steps, pairs))
    script = (
        "import resource, sys, time\n"
        "from quivers.cli import main\n"
        "begin = time.perf_counter()\n"
        f"code = main(['experiment', 'run', {str(path)!r} + ':fit', '--rerun'])\n"
        "print(time.perf_counter() - begin)\n"
        "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)\n"
        "sys.exit(code)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=folder,
        check=True,
    )
    del resource
    lines = done.stdout.strip().splitlines()
    return float(lines[-2]), float(lines[-1])


def _word(random: Random, length: int) -> str:
    return "".join(random.choice(_SYMBOLS) for _ in range(length))


def _noisy(random: Random, word: str) -> str:
    out = []
    for symbol in word:
        roll = random.random()
        if roll < 0.05:
            continue
        out.append(random.choice(_SYMBOLS) if roll < 0.1 else symbol)
        if random.random() < 0.03:
            out.append(random.choice(_SYMBOLS))
    return "".join(out)


def _weights(gradient: bool):
    import torch

    values = (-0.3, -4.0, -3.0, -5.0)
    return tuple(
        torch.tensor(value, dtype=torch.float64, requires_grad=gradient)
        for value in values
    )


def _case(name: str, length: int, repeats: int) -> dict[str, float]:
    import torch

    from quivers.dsl import Compiler, parse
    from quivers.qiec.entries import invoke_entry

    torch.set_num_threads(1)
    random = Random(11)
    if name == "fit_step":
        few, few_peak = _fit(2, 48)
        many, many_peak = _fit(12, 48)
        return {
            "compile_ms": float("nan"),
            "step_ms": 1000 * (many - few) / 10,
            "peak_mb_12_steps": many_peak,
            "peak_mb_2_steps": few_peak,
        }
    if name in ("lexicon_table", "lexicon_table_compile"):
        return _table_case(name, length)
    if name == "per_call":
        return _per_call(length, repeats)
    if name == "study_channel":
        import resource

        from quivers.dsl import Compiler as _Compiler
        from quivers.dsl.modules import interpret_file
        from quivers.qiec.entries import invoke_entry as _invoke

        begin = perf_counter()
        flat = interpret_file(str(_STUDY), roots=(_STUDY.parent,))
        module = _Compiler(
            flat.module, module_name="chan", file_path=str(_STUDY)
        ).qiec_module
        checked = 1000 * (perf_counter() - begin)
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        row: dict[str, float] = {"compile_ms": checked}
        for entry, arguments in (
            ("normalizer", ("bá#ki",)),
            ("adjusted", ("bá#ki", "ba#ki")),
        ):
            _invoke(module, entry, arguments)
            times = []
            for _ in range(repeats):
                begin = perf_counter()
                _invoke(module, entry, arguments)
                times.append(1000 * (perf_counter() - begin))
            row[f"{entry}_ms"] = median(times)
        after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        row["evaluation_peak_growth_mb"] = after - before
        row["peak_mb"] = after
        return row
    start = perf_counter()
    if name in ("lexicon", "lexicon_compile"):
        source = _edit_source() + _lexicon_source(2000) + _LEXICON_QUERY
    else:
        source = _edit_source() + _QUERIES
    module = Compiler(parse(source), module_name="benchmark").qiec_module
    assert module is not None
    compile_ms = 1000 * (perf_counter() - start)
    result: dict[str, float] = {"compile_ms": compile_ms}

    def call(entry: str, *words: str, gradient: bool) -> float:
        weights = _weights(gradient)
        begin = perf_counter()
        value = invoke_entry(module, entry, (*words, *weights)).value
        if gradient:
            torch.autograd.grad(value, weights)
        return 1000 * (perf_counter() - begin)

    if name in ("log_prob_gradient", "log_prob"):
        x = _word(random, length)
        y = _noisy(random, x)
        gradient = name == "log_prob_gradient"
        result["first_ms"] = call("conditional", x, y, gradient=gradient)
        result["median_ms"] = median(
            call("conditional", x, y, gradient=gradient) for _ in range(repeats)
        )
    elif name == "output_mass":
        x = _word(random, length)
        result["first_ms"] = call("mass", x, gradient=True)
        result["median_ms"] = median(
            call("mass", x, gradient=True) for _ in range(repeats)
        )
    elif name == "pairs":
        pairs = []
        for _ in range(256):
            x = _word(random, length)
            pairs.append((x, _noisy(random, x)))
        begin = perf_counter()
        for x, y in pairs:
            call("conditional", x, y, gradient=True)
        result["total_ms"] = 1000 * (perf_counter() - begin)
    elif name == "batch":
        # one batched request of 256 pairs, as the front end's traverse of
        # one query issues it: the handler's runtime, then one backward call
        from quivers.qiec._text_relation import _query_for
        from quivers.qiec.evaluator import RuntimeConstructor, RuntimeRecord
        from quivers.qiec.foreign import TextRelationQuery
        from quivers.qiec.types import STRING

        handler = next(
            h
            for h in module.handlers
            if isinstance(h.foreign, TextRelationQuery)
            and h.foreign.operation == "log_prob"
        )
        adapter = handler.foreign
        assert isinstance(adapter, TextRelationQuery)
        query = _query_for(adapter, "edit")

        def word(tape: int, text: str) -> RuntimeConstructor:
            return RuntimeConstructor(
                constructor=adapter.words[tape][0],
                static_arguments=(),
                result_type=STRING,
                fields=(text,),
            )

        observations = []
        for _ in range(256):
            x = _word(random, length)
            observations.append((word(0, x), word(1, _noisy(random, x))))
        limits = RuntimeRecord(
            labels=("closure", "states", "work"),
            values=(
                torch.tensor(64),
                torch.tensor(100000000),
                torch.tensor(1000000000),
            ),
        )

        def batch() -> float:
            copy, sub, delete, insert = _weights(True)
            fields = {
                "one": torch.tensor(0.0, dtype=torch.float64),
                "copy": copy,
                "sub": sub,
                "del": delete,
                "ins": insert,
                "stop": torch.tensor(-0.1, dtype=torch.float64),
            }
            labels = tuple(sorted(fields))
            record = RuntimeRecord(
                labels=labels, values=tuple(fields[k] for k in labels)
            )
            begin = perf_counter()
            values = query.evaluate_batch(
                (tuple(observations), record, limits), handler.output_type
            )
            assert isinstance(values, torch.Tensor)
            torch.autograd.grad(values.sum(), (copy, sub, delete, insert))
            return 1000 * (perf_counter() - begin)

        result["first_ms"] = batch()
        result["median_ms"] = median(batch() for _ in range(repeats))
    elif name == "lexicon_compile":
        pass
    elif name == "lexicon":
        x = _word(random, length)
        result["first_ms"] = call("normalizer", x, gradient=True)
        result["second_ms"] = call("normalizer", x, gradient=True)
    else:
        raise ValueError(f"unknown case {name!r}")
    return result


def main() -> None:
    """Run every case in a child process and print one table row per case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=(20, 50, 100, 1000))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--length", type=int, default=50, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case is not None:
        print(json.dumps(_case(args.case, args.length, args.repeats)))
        return
    plan = [
        *(("log_prob_gradient", length) for length in args.lengths),
        *(("log_prob", length) for length in args.lengths),
        ("output_mass", 50),
        ("pairs", 50),
        ("batch", 50),
        ("lexicon_compile", 0),
        ("lexicon", 50),
        ("lexicon_table", 50),
        ("lexicon_table_compile", 50000),
        ("per_call", 5),
        ("per_call", 50),
        ("fit_step", 0),
        ("study_channel", 0),
    ]
    print("Case | Length | Compile ms | First ms | Median ms | Other")
    print("--- | --- | --- | --- | --- | ---")
    for name, length in plan:
        command = [
            sys.executable,
            __file__,
            "--case",
            name,
            "--length",
            str(length),
            "--repeats",
            str(args.repeats),
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(f"{name} | {length} | timeout after {args.timeout:.0f} s | | |")
            continue
        if completed.returncode != 0:
            message = completed.stderr.strip().splitlines()[-1:] or ["failed"]
            print(f"{name} | {length} | error: {message[0][:120]} | | |")
            continue
        row = json.loads(completed.stdout.strip().splitlines()[-1])
        other = ", ".join(
            f"{key} {value:.1f}"
            for key, value in row.items()
            if key not in ("compile_ms", "first_ms", "median_ms")
        )
        print(
            f"{name} | {length} | {row['compile_ms']:.0f} | "
            f"{row.get('first_ms', float('nan')):.1f} | "
            f"{row.get('median_ms', float('nan')):.1f} | {other}"
        )


if __name__ == "__main__":
    main()
