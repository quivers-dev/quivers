"""Relations whose arcs are read from a table: entries, arcs, weights, and pins.

A table-backed relation expands to the relation a hand-written
declaration with the same arcs gives: the tests compare the two
specification for specification and through the generated queries,
read a vocabulary of a few thousand entries, check every refusal names
the file, the row, and the value, and run the command line on files.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.core.relations.switches import engine_options
from quivers.dsl import loads, parse
from quivers.dsl._relation_specs import authored_relation_specs
from quivers.dsl.qiec_tooling import qiec_binding_map
from quivers.qiec.content_hash import content_digest
from quivers.qiec.entries import invoke_entry

_OBJECTS = """import std.strings as S

object Phones : {p, a, t, "tʃ"}
object Letters : {p, a, t, c, h}
"""

_LIMITS = "{states = 100000, work = 10000000, closure = 0}"


def _write(directory: Path, name: str, text: str) -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def _specs(source: str):
    return authored_relation_specs(parse(source), "source", "<source>")


def test_entries_expand_to_a_hand_written_trie(tmp_path):
    table = _write(
        tmp_path,
        "lexicon.tsv",
        "phones\tspelling\tlog_prob\n"
        "p a t\tpat\t-1.0\n"
        "p a\tpa\t-2.0\n"
        "tʃ a p\tchap\t-1.5\n",
    )
    source = (
        _OBJECTS + f'\nrelation lexicon [algebra=logprob] from "{table}"\n'
        "    input Phones\n"
        "    output Letters\n"
        "    entries [words=(phones, spelling), weight=log_prob, reading=(split, text)]\n"
        "\nrelation hand [algebra=logprob, states=8]\n"
        "    input Phones\n"
        "    output Letters\n"
        "    initial 0 [weight=0.0]\n"
        "    arc 0 -> 1 [labels=(0, 0), weight=0.0]\n"
        "    arc 1 -> 2 [labels=(1, 1), weight=0.0]\n"
        "    arc 2 -> 3 [labels=(2, 2), weight=0.0]\n"
        "    arc 0 -> 4 [labels=(3, 3), weight=0.0]\n"
        "    arc 4 -> 5 [labels=(1, 4), weight=0.0]\n"
        "    arc 5 -> 6 [labels=(0, 1), weight=0.0]\n"
        "    arc 6 -> 7 [labels=(eps, 0), weight=0.0]\n"
        "    final 3 [weight=-1.0]\n"
        "    final 2 [weight=-2.0]\n"
        "    final 7 [weight=-1.5]\n"
    )
    specs = _specs(source)
    lexicon, hand = specs["lexicon"], specs["hand"]
    for name in ("tapes", "n_states", "arcs", "initial", "final", "weight_names"):
        assert getattr(lexicon, name) == getattr(hand, name), name
    assert lexicon.weight_parameters == hand.weight_parameters
    module = loads(
        source
        + "\nexport define both(x : String, y : String) : LogWeight * LogWeight !{} =\n"
        f"    let a <- lexicon.weight(lexicon.tape0_split(x), lexicon.tape1(y), {{}}, {_LIMITS})\n"
        f"    let b <- hand.weight(hand.tape0_split(x), hand.tape1(y), {{}}, {_LIMITS})\n"
        "    return (a, b)\n"
    ).qiec
    for words, expected in ((("p a", "pa"), -2.0), (("tʃ a p", "chap"), -1.5)):
        left, right = invoke_entry(module, "both", words).value
        assert float(left) == float(right) == expected


def test_weight_names_from_a_column_are_fields_of_the_weights_record(tmp_path):
    table = _write(
        tmp_path,
        "vocab.csv",
        "piece,kind\np a,common\nt,rare\na t,common\n",
    )
    module = loads(
        _OBJECTS + f'\nrelation tokens [algebra=markov] from "{table}"\n'
        "    output Phones\n"
        "    entries [words=(piece), weight=name(kind)]\n"
        "\nexport define score(text : String, common : Real, rare : Real) : Real !{} =\n"
        f"    tokens.weight(tokens.tape0_split(text), {{common = common, rare = rare}}, {_LIMITS})\n"
        "\nexport define counts(text : String) : tokens.Counts !{} =\n"
        f"    tokens.expected_counts(tokens.tape0_split(text), {{common = 0.3, rare = 0.2}}, {_LIMITS})\n"
    ).qiec
    assert float(invoke_entry(module, "score", ("a t", 0.3, 0.2)).value) == 0.3
    assert float(invoke_entry(module, "score", ("t", 0.3, 0.2)).value) == 0.2
    with engine_options(backend="numpy"):
        counts = invoke_entry(module, "counts", ("p a",)).value
    assert dict(zip(counts.labels, map(float, counts.values))) == {
        "common": 1.0,
        "rare": 0.0,
    }
    # The default backend is ArcWeight when it is importable. An expected
    # count is a posterior expectation, and ArcWeight computes each arc's
    # posterior as exp(alpha + w + beta - log Z), accumulating the forward
    # and backward log sums in another order than the one the numpy
    # evaluator differentiates. The one path's posterior is then 1 up to the
    # rounding of a sum of its log weights, a few units in the last place;
    # a field no arc of the path uses has no posterior term and stays 0.
    counts = invoke_entry(module, "counts", ("p a",)).value
    found = dict(zip(counts.labels, map(float, counts.values)))
    assert found["rare"] == 0.0
    assert found["common"] == pytest.approx(
        1.0, rel=0.0, abs=4 * sys.float_info.epsilon
    )


def _vocabulary(count: int, seed: int) -> list[tuple[str, int]]:
    generator = random.Random(seed)
    symbols = ("p", "a", "t", "tʃ")
    seen: dict[str, int] = {}
    while len(seen) < count:
        word = " ".join(
            generator.choice(symbols) for _ in range(generator.randint(1, 8))
        )
        seen.setdefault(word, generator.randint(1, 50))
    return list(seen.items())


def _trie_states(words: list[str]) -> int:
    prefixes = {()}
    for word in words:
        pieces = tuple(word.split())
        prefixes.update(pieces[:end] for end in range(1, len(pieces) + 1))
    return len(prefixes)


def test_a_vocabulary_of_thousands_of_entries_normalizes_its_counts(tmp_path):
    entries = _vocabulary(3000, seed=5)
    table = _write(
        tmp_path,
        "vocab.tsv",
        "piece\tcount\n" + "".join(f"{word}\t{count}\n" for word, count in entries),
    )
    source = (
        _OBJECTS + f'\nrelation tokens [algebra=markov] from "{table}"\n'
        "    output Phones\n"
        "    entries [words=(piece), weight=count, normalize=true]\n"
        "\nexport define score(text : String) : Real !{} =\n"
        f"    tokens.weight(tokens.tape0_split(text), {{}}, {_LIMITS})\n"
    )
    spec = _specs(source)["tokens"]
    assert spec.n_states == _trie_states([word for word, _ in entries])
    assert len(spec.arcs) == spec.n_states - 1
    assert len(spec.final) == 3000
    module = loads(source).qiec
    total = sum(count for _, count in entries)
    for word, count in entries[::600]:
        value = float(invoke_entry(module, "score", (word,)).value)
        assert value == pytest.approx(count / total, rel=1e-12)


def test_a_logprob_table_normalizes_by_log_sum_exp(tmp_path):
    table = _write(tmp_path, "v.tsv", "piece\tscore\np\t1.0\na\t2.0\n")
    module = loads(
        _OBJECTS + f'\nrelation tokens [algebra=logprob] from "{table}"\n'
        "    output Phones\n"
        "    entries [words=(piece), weight=score, normalize=true]\n"
        "\nexport define score(text : String) : LogWeight !{} =\n"
        f"    tokens.weight(tokens.tape0_split(text), {{}}, {_LIMITS})\n"
    ).qiec
    total = math.log(math.exp(1.0) + math.exp(2.0))
    assert float(invoke_entry(module, "score", ("a",)).value) == pytest.approx(
        2.0 - total, rel=1e-12
    )


def test_arcs_read_an_explicit_machine_like_its_hand_written_declaration(tmp_path):
    table = _write(
        tmp_path,
        "bigram.csv",
        "from,to,token,p\nstart,one,p,0.5\none,one,a,0.25\none,,,0.75\nstart,,,0.5\n",
    )
    source = (
        _OBJECTS + f'\nrelation bigram [algebra=markov] from "{table}"\n'
        "    output Phones\n"
        "    arcs [source=from, target=to, labels=(token), weight=p, initial=start]\n"
        "\nrelation hand [algebra=markov, states=2]\n"
        "    output Phones\n"
        "    initial 0 [weight=1.0]\n"
        "    arc 0 -> 1 [labels=(0), weight=0.5]\n"
        "    arc 1 -> 1 [labels=(1), weight=0.25]\n"
        "    final 1 [weight=0.75]\n"
        "    final 0 [weight=0.5]\n"
    )
    specs = _specs(source)
    for name in ("n_states", "arcs", "initial", "final", "weight_names"):
        assert getattr(specs["bigram"], name) == getattr(specs["hand"], name), name
    module = loads(
        source + "\nexport define score(text : String) : Real !{} =\n"
        f"    bigram.weight(bigram.tape0(text), {{}}, {_LIMITS})\n"
    ).qiec
    assert float(invoke_entry(module, "score", ("paa",)).value) == pytest.approx(
        0.5 * 0.25 * 0.25 * 0.75
    )


def test_a_table_backed_relation_composes_with_closure(tmp_path):
    table = _write(tmp_path, "v.tsv", "piece\tp\np a\t0.25\nt\t0.5\n")
    module = loads(
        _OBJECTS + f'\nrelation tokens [algebra=markov] from "{table}"\n'
        "    output Phones\n"
        "    entries [words=(piece), weight=p]\n"
        "\nrelation sentences = closure(tokens)\n"
        "\nexport define score(text : String) : Real !{} =\n"
        f"    sentences.weight(sentences.tape0(text), {{}}, {_LIMITS})\n"
    ).qiec
    assert float(invoke_entry(module, "score", ("patpa",)).value) == pytest.approx(
        0.25 * 0.5 * 0.25
    )


@pytest.mark.parametrize(
    ("text", "clause", "message"),
    [
        (
            "piece\tp\np x\t0.5\n",
            "entries [words=(piece), weight=p]",
            "row 2, column 'piece': symbol 'x' is not in 'Phones'",
        ),
        (
            "piece\tp\npa\t0.5\n",
            "entries [words=(piece), weight=p]",
            "row 2, column 'piece': symbol 'pa' is not in 'Phones'; the cell "
            "spells a word of its symbols, which reading=text reads",
        ),
        (
            "piece\tp\np a\t0.5\np a\t0.25\n",
            "entries [words=(piece), weight=p]",
            "row 3 repeats the entry of row 2",
        ),
        (
            "piece\tp\np a\tlots\n",
            "entries [words=(piece), weight=p]",
            "row 2, column 'p': 'lots' is not a number",
        ),
        (
            "piece\tp\np a\t-0.5\n",
            "entries [words=(piece), weight=p]",
            "row 2, column 'p': -0.5 is negative",
        ),
        (
            "piece\tp\np a\t0.5\n",
            "entries [words=(word), weight=p]",
            "has no column 'word'; its columns are 'piece', 'p'",
        ),
        (
            "piece\tp\np a\t0.5\n",
            "entries [words=(piece), weight=p, order=1]",
            "'order' is not one",
        ),
        (
            "piece\tp\np a\t0.5\n",
            "entries [words=(piece), weight=name(p)]",
            "row 2, column 'p': '0.5' is not a weight name",
        ),
        (
            "piece\tp\np a\t0.5\n",
            "entries [words=(piece), weight=name(piece), normalize=true]",
            "normalize=true divides constant weights",
        ),
        (
            "piece\tp\npax\t0.5\n",
            "entries [words=(piece), weight=p, reading=text]",
            "row 2, column 'piece': 'pax' has a symbol outside 'Phones' at position 2",
        ),
        (
            "from\tto\ttoken\tp\ns\tq\tp\t0.5\nq\t\t\t1.0\nr\ts\ta\t0.5\n",
            "arcs [source=from, target=to, labels=(token), weight=p, initial=s]",
            "state 'r' (first in row 4) is not reachable from an initial state",
        ),
        (
            "from\tto\ttoken\tp\ns\tq\tp\t0.5\ns\tdead\ta\t0.5\nq\t\t\t1.0\n",
            "arcs [source=from, target=to, labels=(token), weight=p, initial=s]",
            "state 'dead' (first in row 3) cannot reach a final state",
        ),
    ],
)
def test_a_table_that_does_not_read_is_refused_with_its_row(
    tmp_path, text, clause, message
):
    table = _write(tmp_path, "t.tsv", text)
    with pytest.raises(Exception) as error:
        _ = loads(
            _OBJECTS + f'\nrelation r [algebra=markov] from "{table}"\n'
            "    output Phones\n"
            f"    {clause}\n"
        ).qiec
    assert message in str(error.value)
    if "'x'" in message:
        # a cell that does not spell a word of the alphabet gets no hint
        assert "reading=text" not in str(error.value)
    if "row" in message or "column" in message:
        assert "t.tsv" in str(error.value)


def test_a_relative_path_needs_the_module_file_and_a_body_has_one_clause(tmp_path):
    with pytest.raises(Exception) as error:
        _ = loads(
            _OBJECTS + '\nrelation r [algebra=markov] from "t.tsv"\n'
            "    output Phones\n"
            "    entries [words=(piece)]\n"
        ).qiec
    assert "this module was not read from a file; write an absolute path" in str(
        error.value
    )
    table = _write(tmp_path, "t.tsv", "piece\np\n")
    with pytest.raises(Exception) as error:
        _ = loads(
            _OBJECTS + f'\nrelation r [algebra=markov] from "{table}"\n'
            "    output Phones\n"
            "    state q\n"
            "    entries [words=(piece)]\n"
        ).qiec
    assert "so its body has only tapes and one entries or arcs clause" in str(
        error.value
    )


def test_a_pin_detects_a_changed_file(tmp_path):
    table = _write(tmp_path, "t.tsv", "piece\tp\np\t0.5\n")
    digest = content_digest(table.read_bytes())
    source = (
        _OBJECTS + f'\nrelation r [algebra=markov] from "{table}" @blake3:{digest}\n'
        "    output Phones\n"
        "    entries [words=(piece), weight=p]\n"
    )
    before = _specs(source)["r"]
    assert before.final == ((1, 1),)
    table.write_text("piece\tp\np\t0.25\n", encoding="utf-8")
    with pytest.raises(Exception) as error:
        _specs(source)
    changed = content_digest(table.read_bytes())
    assert (
        f"t.tsv has content hash blake3:{changed}, not the pinned blake3:{digest}"
        in (str(error.value))
    )
    assert f"pin the new content with @blake3:{changed}" in str(error.value)
    # without a pin the new content is read, and the specification moves
    unpinned = _specs(source.replace(f" @blake3:{digest}", ""))["r"]
    assert unpinned != before


_PROJECT = """import std.strings as S

object Phones : {p, a, t}
object Item : FinSet 1
object Out : Real 1

relation tokens [algebra=markov] from "vocab.tsv"PIN
    output Phones
    entries [words=(piece), weight=p]

export define score(text : String) : Real !{} =
    let lim <- S.limits()
    tokens.weight(tokens.tape0(text), {}, lim)

export program draw(text : String) : Item -> Out
    let w <- score(text)
    return w

experiment scored
    program draw
    fix text = "pa"
    infer sample
    seed 1
"""


def test_check_run_and_a_locked_experiment_on_files(tmp_path, capsys):
    (tmp_path / ".qvr").mkdir()
    table = _write(tmp_path, "vocab.tsv", "piece\tp\np a\t0.25\nt\t0.5\n")
    module = _write(tmp_path, "model.qvr", _PROJECT.replace("PIN", ""))
    assert main(["check", str(module)]) == 0
    assert main(["run", str(module), "score", '"pa"']) == 0
    assert "score = 0.25" in capsys.readouterr().out
    # a locked experiment refuses the unpinned table and names the pin to write
    digest = content_digest(table.read_bytes())
    assert main(["experiment", "run", f"{module}:scored", "--locked"]) != 0
    assert f"write @blake3:{digest} after the path" in capsys.readouterr().err
    _write(tmp_path, "model.qvr", _PROJECT.replace("PIN", f" @blake3:{digest}"))
    assert main(["check", str(module)]) == 0
    assert main(["experiment", "run", f"{module}:scored", "--locked"]) == 0


def test_tooling_names_the_members_of_a_table_relation_without_its_file():
    bindings = qiec_binding_map(
        parse(
            _OBJECTS + '\nrelation tokens [algebra=markov] from "missing.tsv"\n'
            "    output Phones\n"
            "    entries [words=(piece), weight=name(kind)]\n"
            "\nrelation sentences = closure(tokens)\n"
        )
    )
    for relation in ("tokens", "sentences"):
        assert bindings[relation].kind == "relation"
        for member in ("weight", "best", "sample", "expected_counts", "text0"):
            assert bindings[f"{relation}.{member}"].kind == "computation"
        assert bindings[f"{relation}.tape0"].kind == "constructor"
    assert bindings["tokens.expected_arc_counts"].kind == "computation"


def _lock_entries(directory: Path) -> list[dict[str, object]]:
    import json

    lock = json.loads((directory / "qvr.experiments.lock").read_text(encoding="utf-8"))
    return [entry for entry in lock["inputs"] if entry["role"] == "relation"]


def test_the_lockfile_pins_a_relation_table_for_locked_runs(tmp_path, capsys):
    (tmp_path / ".qvr").mkdir()
    table = _write(tmp_path, "vocab.tsv", "piece\tp\np a\t0.25\nt\t0.5\n")
    module = _write(tmp_path, "model.qvr", _PROJECT.replace("PIN", ""))
    target = f"{module}:scored"
    assert main(["experiment", "lock", target]) == 0
    digest = content_digest(table.read_bytes())
    assert _lock_entries(tmp_path) == [
        {
            "module": "model.qvr",
            "experiment": "",
            "role": "relation",
            "name": "tokens",
            "path": "vocab.tsv",
            "reader": "relation.tsv",
            "pin": {"algorithm": "blake3", "digest": digest},
            # a locked input names a path or a package data dependency, and
            # a relation table reads a path
            "dependency": "",
        }
    ]
    capsys.readouterr()
    # the lockfile pin stands in for an inline pin under --locked
    assert main(["experiment", "run", target, "--locked"]) == 0
    capsys.readouterr()
    # a changed table is refused with and without --locked, naming the remedy
    table.write_text("piece\tp\np a\t0.5\nt\t0.5\n", encoding="utf-8")
    changed = content_digest(table.read_bytes())
    for flags in (["--locked"], []):
        assert main(["experiment", "run", target, *flags]) != 0
        error = capsys.readouterr().err
        assert f"vocab.tsv has content hash blake3:{changed}, not the" in error
        assert f"blake3:{digest} that qvr.experiments.lock pins" in error
        assert f"qvr experiment lock {target} --update" in error
    # locking again refuses the change until it is accepted with --update
    assert main(["experiment", "lock", target]) != 0
    assert "changed since it was locked" in capsys.readouterr().err
    assert main(["experiment", "lock", target, "--update"]) == 0
    assert _lock_entries(tmp_path)[0]["pin"] == {
        "algorithm": "blake3",
        "digest": changed,
    }
    assert main(["experiment", "run", target, "--locked"]) == 0


_TABLES = """object Phones : {p, a, t}

export relation tokens [algebra=markov] from "vocab.tsv"
    output Phones
    entries [words=(piece), weight=p]
"""

_LITERATE = """# Notes

A vocabulary beside this document.

```qvr
object Phones : {p, a, t}

export relation words [algebra=markov] from "words.tsv"
    output Phones
    entries [words=(piece), weight=p]
```
"""

_IMPORTING = """import std.strings as S
import lex.tables as L
import doc.notes as N

object Item : FinSet 1
object Out : Real 1

export define score(text : String) : Real !{} =
    let lim <- S.limits()
    let a <- L.tokens.weight(L.tokens.tape0(text), {}, lim)
    let b <- N.words.weight(N.words.tape0(text), {}, lim)
    return a + b

export program draw(text : String) : Item -> Out
    let w <- score(text)
    return w

experiment scored
    program draw
    fix text = "p"
    infer sample
    seed 1
"""


def test_an_imported_module_reads_its_table_beside_its_own_file(tmp_path, capsys):
    # a package of two directories and a literate module, each reading a
    # table beside its own file; the root module sits in a third directory
    # that has a decoy table of the same name, which must not be read
    (tmp_path / ".qvr").mkdir()
    for directory in ("lex", "doc", "app"):
        (tmp_path / directory).mkdir()
    lexicon = _write(tmp_path / "lex", "vocab.tsv", "piece\tp\np\t0.25\n")
    _write(tmp_path / "lex", "tables.qvr", _TABLES)
    words = _write(tmp_path / "doc", "words.tsv", "piece\tp\np\t0.5\n")
    _write(tmp_path / "doc", "notes.qvr.md", _LITERATE)
    _write(tmp_path / "app", "vocab.tsv", "piece\tp\np\t0.125\n")
    _write(tmp_path / "app", "words.tsv", "piece\tp\np\t0.125\n")
    module = _write(tmp_path / "app", "model.qvr", _IMPORTING)
    root = ["--root", str(tmp_path)]
    assert main(["check", str(module), *root]) == 0
    capsys.readouterr()
    assert main(["run", str(module), "score", '"p"', *root]) == 0
    assert "score = 0.75" in capsys.readouterr().out
    target = f"{module}:scored"
    assert main(["experiment", "lock", target, *root]) == 0
    entries = {entry["module"]: entry for entry in _lock_entries(tmp_path)}
    assert set(entries) == {"lex/tables.qvr", "doc/notes.qvr.md"}
    assert entries["lex/tables.qvr"]["name"] == "tokens"
    assert entries["lex/tables.qvr"]["path"] == "vocab.tsv"
    assert entries["lex/tables.qvr"]["pin"] == {
        "algorithm": "blake3",
        "digest": content_digest(lexicon.read_bytes()),
    }
    assert entries["doc/notes.qvr.md"]["name"] == "words"
    assert entries["doc/notes.qvr.md"]["pin"] == {
        "algorithm": "blake3",
        "digest": content_digest(words.read_bytes()),
    }
    capsys.readouterr()
    assert main(["experiment", "run", target, "--locked", *root]) == 0
    # a changed table of the imported module is refused at the relation
    # in that module's file
    lexicon.write_text("piece\tp\np\t0.75\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["experiment", "run", target, *root]) != 0
    error = capsys.readouterr().err
    assert "tables.qvr:3:7" in error
    assert "relation 'tokens'" in error


_FIT = """import std.strings as S
IMPORTS
object Item : FinSet 1
object Out : Real 1

TABLE
export define score(text : String) : Real !{} =
    let lim <- S.limits()
    SCORE

export program draw(text : String, y : Real) : Item -> Out
    let w <- score(text)
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = b * w
    observe y <- Normal(loc=mu, scale=1.0)
    return b

experiment fitted
    program draw
    fix text = "p"
    fix y = 0.5
    infer svi(steps = 2)
    seed 1
"""

_OWN_TABLE = """object Phones : {p, a, t}

relation tokens [algebra=markov] from "vocab.tsv"
    output Phones
    entries [words=(piece), weight=p]
"""


@pytest.mark.parametrize("layout", ["plain", "literate", "imported", "linked"])
def test_a_fit_experiment_reads_relative_tables_from_any_directory(
    tmp_path, monkeypatch, capsys, layout
):
    # the fit compiles the program from its source: each table is still
    # read beside the module that declares it, whatever the working
    # directory, and a decoy of the same name beside the root is not read
    project = tmp_path / "project"
    project.mkdir()
    (project / ".qvr").mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _write(elsewhere, "vocab.tsv", "not a table\n")
    if layout == "imported":
        for directory in ("lex", "doc", "app"):
            (project / directory).mkdir()
        _write(project / "lex", "vocab.tsv", "piece\tp\np\t0.25\n")
        _write(project / "lex", "tables.qvr", _TABLES)
        _write(project / "doc", "words.tsv", "piece\tp\np\t0.5\n")
        _write(project / "doc", "notes.qvr.md", _LITERATE)
        _write(project / "app", "vocab.tsv", "not a table\n")
        _write(project / "app", "words.tsv", "not a table\n")
        source = (
            _FIT.replace("IMPORTS", "import lex.tables as L\nimport doc.notes as N\n")
            .replace("TABLE\n", "")
            .replace(
                "    SCORE",
                "    let a <- L.tokens.weight(L.tokens.tape0(text), {}, lim)\n"
                "    let b <- N.words.weight(N.words.tape0(text), {}, lim)\n"
                "    return a + b",
            )
        )
        module = _write(project / "app", "model.qvr", source)
        extra = ["--root", str(project)]
    else:
        _write(project, "vocab.tsv", "piece\tp\np\t0.25\n")
        imports = ""
        score = "    tokens.weight(tokens.tape0(text), {}, lim)"
        if layout == "linked":
            _write(
                project,
                "contract.qvr",
                "export signature Calibration\n"
                "    define scale() : Real !{}\n\n"
                "hole Cal : Calibration\n",
            )
            _write(
                project,
                "unit.qvr",
                "export define scale() : Real !{} =\n    return 1.0\n",
            )
            imports = "import contract\nimport Cal\nlink Cal = unit\n"
            score = (
                "    let w <- tokens.weight(tokens.tape0(text), {}, lim)\n"
                "    let s <- Cal.scale()\n"
                "    return w * s"
            )
        source = (
            _FIT.replace("IMPORTS", imports)
            .replace("TABLE", _OWN_TABLE)
            .replace("    SCORE", score)
        )
        if layout in {"literate", "linked"}:
            module = _write(
                project, "model.qvr.md", "# Model\n\n```qvr\n" + source + "```\n"
            )
        else:
            module = _write(project, "model.qvr", source)
        extra = []
    monkeypatch.chdir(elsewhere)
    capsys.readouterr()
    assert main(["experiment", "run", f"{module}:fitted", *extra]) == 0
    out = capsys.readouterr().out
    assert "computed" in out and "b: mean" in out
